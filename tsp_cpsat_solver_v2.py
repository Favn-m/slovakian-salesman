#!/usr/bin/env python3
"""Solve the Slovakia city road-TSP with OR-Tools CP-SAT.

Inputs:
  cities_snapped.csv - one row per city, in the same order as dist_km.npy
  dist_km.npy       - directed road distances in kilometres (n x n)

The CP-SAT model uses AddCircuit for one directed Hamiltonian circuit.
Optional major-city spacing constrains every along-route gap between
consecutive cities whose population is above the threshold, including the
wrap-around gap.

Before CP-SAT, the script builds several Nearest-Neighbor tours and improves
them with an asymmetric-TSP-compatible 2-opt move. A hint is supplied to
CP-SAT only when the heuristic tour satisfies all enabled model constraints.

Progress is printed by default, including input loading, heuristic search,
model construction, CP-SAT presolve/search, incumbent updates and final stats.

Example (Windows PowerShell):
  py tsp_cpsat_solver.py --start-city "Bratislava" --time-limit 3600 --workers 8

Requires: numpy, pandas, ortools
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model


# ---------------------------------------------------------------------------
# Small utilities and input validation
# ---------------------------------------------------------------------------


def progress(message: str, started_at: float) -> None:
    elapsed = time.perf_counter() - started_at
    print(f"[{elapsed:8.1f}s] {message}", flush=True)


def parse_population(value: object) -> int:
    """Parse population values such as 432801 or '9 208'."""
    cleaned = re.sub(r"\s+", "", str(value))
    if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
        raise ValueError(f"Missing/invalid population value: {value!r}")
    return int(float(cleaned.replace(",", ".")))


def load_inputs(
    csv_path: Path,
    matrix_path: Path,
    population_threshold: int,
    started_at: float,
) -> Tuple[pd.DataFrame, np.ndarray, List[int]]:
    progress(f"Loading city CSV: {csv_path}", started_at)
    cities = pd.read_csv(csv_path)

    required = {"name", "population"}
    missing = required - set(cities.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    if cities.empty:
        raise ValueError("The city CSV is empty.")
    if cities["name"].isna().any():
        raise ValueError("Some city names are missing.")
    if cities["name"].duplicated().any():
        duplicates = cities.loc[cities["name"].duplicated(), "name"].tolist()
        raise ValueError(f"Duplicate city names found: {duplicates}")

    populations = [parse_population(v) for v in cities["population"]]
    cities = cities.copy()
    cities["population_int"] = populations

    progress(f"Loading distance matrix: {matrix_path}", started_at)
    distances_km = np.load(matrix_path)
    n = len(cities)
    if distances_km.shape != (n, n):
        raise ValueError(
            f"Distance matrix shape {distances_km.shape} does not match "
            f"the {n} CSV rows. Expected {(n, n)}."
        )
    if not np.isfinite(distances_km).all():
        raise ValueError("Distance matrix contains NaN or infinite values.")
    if (distances_km < 0).any():
        raise ValueError("Distance matrix contains negative distances.")
    if not np.allclose(np.diag(distances_km), 0.0, atol=1e-8):
        raise ValueError("Distance matrix diagonal must be zero.")

    # CP-SAT works with integer coefficients; keep sub-metre precision rounded
    # to the nearest metre. The matrix is directed and may be asymmetric.
    distances_m = np.rint(distances_km * 1000.0).astype(np.int64)
    off_diagonal = ~np.eye(n, dtype=bool)
    if (distances_m[off_diagonal] <= 0).any():
        raise ValueError(
            "Every off-diagonal distance must be positive after rounding to metres."
        )

    major_indices = [i for i, p in enumerate(populations) if p > population_threshold]
    progress(
        f"Loaded {n} cities; matrix {n}x{n}; "
        f"{len(major_indices)} major cities (> {population_threshold}).",
        started_at,
    )
    return cities, distances_m, major_indices


# ---------------------------------------------------------------------------
# Heuristic: multi-start Nearest Neighbor + asymmetric 2-opt
# ---------------------------------------------------------------------------


def rotate_route(route: Sequence[int], start_index: int) -> List[int]:
    """Rotate a cycle so that start_index is first without changing its order."""
    try:
        position = route.index(start_index)
    except ValueError as exc:
        raise ValueError("The heuristic route does not contain the selected start city.") from exc
    return list(route[position:]) + list(route[:position])


def nearest_neighbor_tour(
    distances_m: np.ndarray,
    source: int,
    rng: random.Random,
    candidate_pool: int = 3,
) -> List[int]:
    """Build a directed NN tour; randomize among the nearest few choices."""
    n = int(distances_m.shape[0])
    unvisited = np.ones(n, dtype=bool)
    unvisited[source] = False
    route = [source]
    current = source

    while len(route) < n:
        candidates = np.flatnonzero(unvisited)
        costs = distances_m[current, candidates]
        order = np.argsort(costs, kind="stable")
        pool_size = max(1, min(candidate_pool, len(order)))
        # Randomized restricted candidate list provides diverse NN starts.
        choice_pos = rng.randrange(pool_size)
        next_city = int(candidates[int(order[choice_pos])])
        route.append(next_city)
        unvisited[next_city] = False
        current = next_city

    return route


def route_distance_m(route: Sequence[int], distances_m: np.ndarray) -> int:
    return sum(
        int(distances_m[route[i], route[(i + 1) % len(route)]])
        for i in range(len(route))
    )


def major_spacing_report(
    route: Sequence[int],
    distances_m: np.ndarray,
    major_indices: Sequence[int],
    spacing_tolerance: float,
    enforce_spacing: bool = True,
) -> Dict[str, object]:
    """Evaluate major-city gaps using the exact integer inequalities in the model."""
    total_m = route_distance_m(route, distances_m)
    majors = set(major_indices)
    majors_in_route = [city for city in route if city in majors]
    k = len(majors_in_route)

    if not enforce_spacing or k < 2:
        return {
            "feasible": True,
            "max_abs_deviation_percent": 0.0,
            "gaps_m": [],
            "total_m": total_m,
            "violation_m": 0.0,
        }

    scale = 100
    lower_pct = int(round((1.0 - spacing_tolerance) * scale))
    upper_pct = int(round((1.0 + spacing_tolerance) * scale))
    cumulative_at: Dict[int, int] = {}
    running = 0
    for pos, city in enumerate(route):
        cumulative_at[city] = running
        nxt = route[(pos + 1) % len(route)]
        running += int(distances_m[city, nxt])

    gaps: List[int] = []
    deviations: List[float] = []
    feasible = True
    violation_m = 0.0
    for pos, city in enumerate(majors_in_route):
        next_city = majors_in_route[(pos + 1) % k]
        gap = (cumulative_at[next_city] - cumulative_at[city]) % total_m
        gaps.append(gap)
        # Compare using the same integer-scaled inequalities as CP-SAT.
        left = scale * k * gap
        low = lower_pct * total_m
        high = upper_pct * total_m
        if left < low:
            feasible = False
            violation_m += (low - left) / (scale * k)
        elif left > high:
            feasible = False
            violation_m += (left - high) / (scale * k)
        deviations.append(abs((gap * k / total_m) - 1.0) * 100.0)

    return {
        "feasible": feasible,
        "max_abs_deviation_percent": max(deviations, default=0.0),
        "gaps_m": gaps,
        "total_m": total_m,
        "violation_m": violation_m,
    }


def two_opt_atsp(
    route: Sequence[int],
    distances_m: np.ndarray,
    max_passes: int = 50,
) -> Tuple[List[int], int, int]:
    """Best-improvement 2-opt for ATSP, accounting for reversed internal arcs.

    Reversing a segment changes not only its two boundary arcs but also the
    direction/cost of every arc inside that segment. Prefix sums make each
    candidate move's exact cost delta O(1), so a full pass is O(n^2).
    """
    current = list(route)
    n = len(current)
    current_cost = route_distance_m(current, distances_m)
    passes_done = 0

    for _ in range(max_passes):
        # prefix[t] = sum of reverse-vs-forward internal-edge deltas for
        # route edges with positions < t.
        prefix = [0]
        for t in range(n - 1):
            a = current[t]
            b = current[t + 1]
            reverse_delta = int(distances_m[b, a]) - int(distances_m[a, b])
            prefix.append(prefix[-1] + reverse_delta)

        best_delta = 0
        best_i = -1
        best_j = -1

        # Cut edges (i -> i+1) and (j -> j+1), then reverse [i+1, j].
        # j=n-1 is allowed, so the complete reversal of the cycle orientation
        # (while keeping the selected start at position 0) is considered too.
        for i in range(n - 2):
            a = current[i]
            first = current[i + 1]
            old_left = int(distances_m[a, first])
            for j in range(i + 2, n):
                last = current[j]
                after = current[(j + 1) % n]
                boundary_delta = (
                    int(distances_m[a, last])
                    + int(distances_m[first, after])
                    - old_left
                    - int(distances_m[last, after])
                )
                internal_delta = prefix[j] - prefix[i + 1]
                delta = boundary_delta + internal_delta
                if delta < best_delta:
                    best_delta = delta
                    best_i = i
                    best_j = j

        if best_i < 0:
            break
        current[best_i + 1 : best_j + 1] = reversed(
            current[best_i + 1 : best_j + 1]
        )
        current_cost += best_delta
        passes_done += 1

    # Guard against implementation mistakes in the incremental delta logic.
    verified_cost = route_distance_m(current, distances_m)
    if verified_cost != current_cost:
        raise RuntimeError(
            f"ATSP 2-opt cost mismatch: incremental={current_cost}, verified={verified_cost}"
        )
    return current, verified_cost, passes_done


def two_opt_atsp_preserving_spacing(
    route: Sequence[int],
    distances_m: np.ndarray,
    major_indices: Sequence[int],
    spacing_tolerance: float,
    max_passes: int = 50,
) -> Tuple[List[int], int, int]:
    """Improve an already-feasible ATSP tour without violating major spacing."""
    current = list(route)
    n = len(current)
    current_cost = route_distance_m(current, distances_m)
    current_report = major_spacing_report(
        current, distances_m, major_indices, spacing_tolerance, enforce_spacing=True
    )
    if not current_report["feasible"]:
        raise ValueError("Spacing-preserving 2-opt requires a feasible starting tour.")

    passes_done = 0
    for _ in range(max_passes):
        prefix = [0]
        for t in range(n - 1):
            a = current[t]
            b = current[t + 1]
            prefix.append(
                prefix[-1]
                + int(distances_m[b, a])
                - int(distances_m[a, b])
            )

        best_delta = 0
        best_i = -1
        best_j = -1
        for i in range(n - 2):
            a = current[i]
            first = current[i + 1]
            old_left = int(distances_m[a, first])
            for j in range(i + 2, n):
                last = current[j]
                after = current[(j + 1) % n]
                boundary_delta = (
                    int(distances_m[a, last])
                    + int(distances_m[first, after])
                    - old_left
                    - int(distances_m[last, after])
                )
                delta = boundary_delta + prefix[j] - prefix[i + 1]
                if delta >= best_delta:
                    continue

                candidate = (
                    current[: i + 1]
                    + list(reversed(current[i + 1 : j + 1]))
                    + current[j + 1 :]
                )
                report = major_spacing_report(
                    candidate,
                    distances_m,
                    major_indices,
                    spacing_tolerance,
                    enforce_spacing=True,
                )
                if report["feasible"]:
                    best_delta = delta
                    best_i = i
                    best_j = j

        if best_i < 0:
            break
        current[best_i + 1 : best_j + 1] = reversed(
            current[best_i + 1 : best_j + 1]
        )
        current_cost += best_delta
        passes_done += 1

    verified_cost = route_distance_m(current, distances_m)
    final_report = major_spacing_report(
        current, distances_m, major_indices, spacing_tolerance, enforce_spacing=True
    )
    if verified_cost != current_cost or not final_report["feasible"]:
        raise RuntimeError("Spacing-preserving ATSP 2-opt validation failed.")
    return current, verified_cost, passes_done


def spacing_anneal_repair(
    initial_route: Sequence[int],
    distances_m: np.ndarray,
    major_indices: Sequence[int],
    spacing_tolerance: float,
    iterations: int,
    penalty_weight: float,
    random_seed: int,
    started_at: float,
) -> Optional[Dict[str, object]]:
    """Use a penalized random 2-opt walk to find a spacing-feasible tour.

    The penalty is measured in metres of gap violation. This heuristic does
    not prove feasibility of the mathematical model; it only tries to produce
    a valid warm-start tour. CP-SAT remains responsible for the exact solve.
    """
    if iterations <= 0 or len(major_indices) < 2:
        return None

    rng = random.Random(random_seed)
    current = list(initial_route)
    current_report = major_spacing_report(
        current, distances_m, major_indices, spacing_tolerance, enforce_spacing=True
    )
    current_cost = int(current_report["total_m"])
    current_violation = float(current_report["violation_m"])
    current_score = current_cost + penalty_weight * current_violation

    best_feasible: Optional[Dict[str, object]] = None
    if current_report["feasible"]:
        best_feasible = {
            "route": current[:],
            "distance_m": current_cost,
            "spacing": current_report,
        }

    n = len(current)
    temperature_start = 500_000.0
    temperature_end = 5_000.0
    progress(
        f"Repairing major-city spacing with penalized 2-opt ({iterations:,} moves max; "
        f"penalty weight={penalty_weight:g})...",
        started_at,
    )

    for step in range(iterations):
        i = rng.randrange(0, n - 2)
        j = rng.randrange(i + 2, n)
        a = current[i]
        first = current[i + 1]
        last = current[j]
        after = current[(j + 1) % n]

        delta = (
            int(distances_m[a, last])
            + int(distances_m[first, after])
            - int(distances_m[a, first])
            - int(distances_m[last, after])
        )
        for t in range(i + 1, j):
            delta += (
                int(distances_m[current[t + 1], current[t]])
                - int(distances_m[current[t], current[t + 1]])
            )

        candidate = (
            current[: i + 1]
            + list(reversed(current[i + 1 : j + 1]))
            + current[j + 1 :]
        )
        candidate_cost = current_cost + delta
        candidate_report = major_spacing_report(
            candidate,
            distances_m,
            major_indices,
            spacing_tolerance,
            enforce_spacing=True,
        )
        candidate_violation = float(candidate_report["violation_m"])
        candidate_score = candidate_cost + penalty_weight * candidate_violation

        if candidate_report["feasible"]:
            if best_feasible is None or candidate_cost < int(best_feasible["distance_m"]):
                best_feasible = {
                    "route": candidate[:],
                    "distance_m": candidate_cost,
                    "spacing": candidate_report,
                }

        fraction = step / max(1, iterations - 1)
        temperature = temperature_start * (
            (temperature_end / temperature_start) ** fraction
        )
        accept = candidate_score <= current_score
        if not accept:
            probability = math.exp(
                max(-60.0, min(0.0, (current_score - candidate_score) / temperature))
            )
            accept = rng.random() < probability

        if accept:
            current = candidate
            current_cost = candidate_cost
            current_violation = candidate_violation
            current_score = candidate_score

        if (step + 1) % max(1, iterations // 5) == 0:
            best_text = (
                f"{int(best_feasible['distance_m']) / 1000.0:.1f} km"
                if best_feasible is not None
                else "not found yet"
            )
            progress(
                f"  spacing repair {step + 1:,}/{iterations:,}; "
                f"best feasible tour: {best_text}.",
                started_at,
            )

    if best_feasible is not None:
        verified_cost = route_distance_m(best_feasible["route"], distances_m)
        verified_spacing = major_spacing_report(
            best_feasible["route"],
            distances_m,
            major_indices,
            spacing_tolerance,
            enforce_spacing=True,
        )
        if verified_cost != int(best_feasible["distance_m"]) or not verified_spacing["feasible"]:
            raise RuntimeError("Spacing-repair warm start failed final validation.")
        best_feasible["distance_m"] = verified_cost
        best_feasible["spacing"] = verified_spacing
        progress(
            f"Spacing repair found a feasible tour: "
            f"{verified_cost / 1000.0:.2f} km.",
            started_at,
        )
    else:
        progress("Spacing repair did not find a feasible tour; CP-SAT will start without a hint.", started_at)
    return best_feasible


def build_heuristic_seed(
    distances_m: np.ndarray,
    major_indices: Sequence[int],
    start_index: int,
    spacing_tolerance: float,
    enforce_spacing: bool,
    number_of_starts: int,
    candidate_pool: int,
    two_opt_passes: int,
    spacing_repair_iterations: int,
    feasible_two_opt_passes: int,
    spacing_penalty_weight: float,
    random_seed: int,
    started_at: float,
) -> Dict[str, object]:
    """Find a strong tour and, when needed, repair it to satisfy spacing."""
    n = int(distances_m.shape[0])
    rng = random.Random(random_seed)

    if n <= number_of_starts:
        source_starts = list(range(n))
    else:
        source_starts = [start_index]
        remaining = [i for i in range(n) if i != start_index]
        rng.shuffle(remaining)
        source_starts.extend(remaining[: max(0, number_of_starts - 1)])

    best_any: Optional[Dict[str, object]] = None
    best_penalized: Optional[Dict[str, object]] = None
    best_feasible: Optional[Dict[str, object]] = None
    progress(
        f"Building heuristic seed: {len(source_starts)} NN starts, "
        f"ATSP 2-opt up to {two_opt_passes} passes each.",
        started_at,
    )

    for candidate_no, source in enumerate(source_starts, start=1):
        nn_route = nearest_neighbor_tour(
            distances_m, source, rng, candidate_pool=candidate_pool
        )
        nn_route = rotate_route(nn_route, start_index)
        improved_route, distance_m, passes_done = two_opt_atsp(
            nn_route, distances_m, max_passes=two_opt_passes
        )
        spacing = major_spacing_report(
            improved_route,
            distances_m,
            major_indices,
            spacing_tolerance,
            enforce_spacing=enforce_spacing,
        )
        result: Dict[str, object] = {
            "route": improved_route,
            "distance_m": distance_m,
            "spacing": spacing,
            "source_start": source,
            "two_opt_passes": passes_done,
        }

        if best_any is None or distance_m < int(best_any["distance_m"]):
            best_any = result
        if bool(spacing["feasible"]):
            if best_feasible is None or distance_m < int(best_feasible["distance_m"]):
                best_feasible = result
        score = distance_m + spacing_penalty_weight * float(spacing["violation_m"])
        if best_penalized is None or score < float(best_penalized["score"]):
            result["score"] = score
            best_penalized = result

        progress(
            f"Heuristic {candidate_no}/{len(source_starts)}: "
            f"{distance_m / 1000.0:.2f} km; "
            f"spacing={'OK' if spacing['feasible'] else 'violated'}; "
            f"violation={float(spacing['violation_m']) / 1000.0:.1f} km; "
            f"2-opt passes={passes_done}.",
            started_at,
        )

    if best_any is None or best_penalized is None:
        raise RuntimeError("The heuristic failed to construct any tour.")

    if not enforce_spacing:
        chosen = dict(best_any)
        chosen["hint_usable"] = True
        progress(
            f"Heuristic best: {int(chosen['distance_m']) / 1000.0:.2f} km; "
            "no extra spacing constraint to repair.",
            started_at,
        )
        return chosen

    # If a feasible NN tour already exists, start from the shortest such tour.
    repaired: Optional[Dict[str, object]] = None
    if best_feasible is not None:
        repaired = best_feasible
        repaired = {
            "route": list(repaired["route"]),
            "distance_m": int(repaired["distance_m"]),
            "spacing": repaired["spacing"],
        }
    else:
        repaired = spacing_anneal_repair(
            initial_route=best_penalized["route"],
            distances_m=distances_m,
            major_indices=major_indices,
            spacing_tolerance=spacing_tolerance,
            iterations=spacing_repair_iterations,
            penalty_weight=spacing_penalty_weight,
            random_seed=random_seed + 7919,
            started_at=started_at,
        )

    if repaired is not None and feasible_two_opt_passes > 0:
        progress("Improving the feasible seed with spacing-preserving ATSP 2-opt...", started_at)
        improved, improved_cost, preserved_passes = two_opt_atsp_preserving_spacing(
            repaired["route"],
            distances_m,
            major_indices,
            spacing_tolerance,
            max_passes=feasible_two_opt_passes,
        )
        repaired = {
            "route": improved,
            "distance_m": improved_cost,
            "spacing": major_spacing_report(
                improved,
                distances_m,
                major_indices,
                spacing_tolerance,
                enforce_spacing=True,
            ),
        }
        progress(
            f"Spacing-preserving 2-opt completed {preserved_passes} improving passes; "
            f"seed length={improved_cost / 1000.0:.2f} km.",
            started_at,
        )

    if repaired is not None:
        repaired["hint_usable"] = True
        chosen = repaired
    else:
        chosen = dict(best_any)
        chosen["hint_usable"] = False

    progress(
        "Heuristic best: "
        f"{int(chosen['distance_m']) / 1000.0:.2f} km; "
        f"spacing={'feasible' if chosen['hint_usable'] else 'NOT feasible'}.",
        started_at,
    )
    return chosen


def add_route_hint(
    model: cp_model.CpModel,
    x: Dict[Tuple[int, int], cp_model.IntVar],
    total_distance_var: cp_model.IntVar,
    cumulative_vars: Sequence[cp_model.IntVar],
    route: Sequence[int],
    distances_m: np.ndarray,
) -> None:
    """Add a complete, feasible assignment hint for arcs and cumulative vars."""
    n = len(route)
    selected = {(route[i], route[(i + 1) % n]) for i in range(n)}
    for (i, j), var in x.items():
        model.AddHint(var, 1 if (i, j) in selected else 0)

    cumulative_by_city: Dict[int, int] = {}
    running = 0
    for pos, city in enumerate(route):
        cumulative_by_city[city] = running
        nxt = route[(pos + 1) % n]
        running += int(distances_m[city, nxt])

    model.AddHint(total_distance_var, running)
    for city, value in cumulative_by_city.items():
        model.AddHint(cumulative_vars[city], value)


# ---------------------------------------------------------------------------
# CP-SAT model
# ---------------------------------------------------------------------------


def add_reified_equal(model: cp_model.CpModel, var, value: int, name: str):
    """Return a Boolean equivalent to (var == value)."""
    b = model.NewBoolVar(name)
    model.Add(var == value).OnlyEnforceIf(b)
    model.Add(var != value).OnlyEnforceIf(b.Not())
    return b


def build_model(
    distances_m: np.ndarray,
    major_indices: Sequence[int],
    start_index: int,
    spacing_tolerance: float,
    enforce_major_spacing: bool,
    started_at: float,
):
    n = int(distances_m.shape[0])
    max_edge = int(distances_m.max())
    max_total = n * max_edge
    k = len(major_indices)

    model = cp_model.CpModel()

    progress(f"Building CP-SAT arc variables ({n * (n - 1):,})...", started_at)
    x: Dict[Tuple[int, int], cp_model.IntVar] = {}
    arcs = []
    count = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            var = model.NewBoolVar(f"x_{i}_{j}")
            x[i, j] = var
            arcs.append((i, j, var))
            count += 1
        if (i + 1) % 25 == 0 or i == n - 1:
            progress(f"  arc variables created: {count:,}/{n * (n - 1):,}", started_at)

    progress("Adding AddCircuit Hamiltonian-cycle constraint...", started_at)
    model.AddCircuit(arcs)

    progress("Adding total-distance objective...", started_at)
    total_distance = model.NewIntVar(1, max_total, "total_distance_m")
    model.Add(
        total_distance
        == sum(int(distances_m[i, j]) * x[i, j] for i, j in x)
    )
    model.Minimize(total_distance)

    progress("Adding cumulative-distance variables and arc links...", started_at)
    cumulative = [
        model.NewIntVar(0, max_total, f"cumulative_m_{i}") for i in range(n)
    ]
    model.Add(cumulative[start_index] == 0)
    for (i, j), var in x.items():
        d = int(distances_m[i, j])
        if j == start_index:
            model.Add(total_distance == cumulative[i] + d).OnlyEnforceIf(var)
        else:
            model.Add(cumulative[j] == cumulative[i] + d).OnlyEnforceIf(var)

    spacing_enabled = enforce_major_spacing and k >= 2
    if spacing_enabled:
        progress(
            f"Adding major-city order and spacing constraints for {k} cities...",
            started_at,
        )
        before: Dict[Tuple[int, int], cp_model.IntVar] = {}
        for a_pos, a in enumerate(major_indices):
            for b in major_indices[a_pos + 1 :]:
                b_ab = model.NewBoolVar(f"major_{a}_before_{b}")
                b_ba = model.NewBoolVar(f"major_{b}_before_{a}")
                before[a, b] = b_ab
                before[b, a] = b_ba
                model.Add(b_ab + b_ba == 1)
                model.Add(cumulative[a] < cumulative[b]).OnlyEnforceIf(b_ab)
                model.Add(cumulative[a] > cumulative[b]).OnlyEnforceIf(b_ba)

        ranks: Dict[int, cp_model.IntVar] = {}
        for city in major_indices:
            rank = model.NewIntVar(0, k - 1, f"major_rank_{city}")
            earlier = [before[other, city] for other in major_indices if other != city]
            model.Add(rank == sum(earlier))
            ranks[city] = rank

        scale = 100
        lower_pct = int(round((1.0 - spacing_tolerance) * scale))
        upper_pct = int(round((1.0 + spacing_tolerance) * scale))

        for i in major_indices:
            for j in major_indices:
                if i == j:
                    continue
                is_next = model.NewBoolVar(f"major_{i}_next_{j}")
                model.Add(ranks[j] == ranks[i] + 1).OnlyEnforceIf(is_next)
                model.Add(ranks[j] != ranks[i] + 1).OnlyEnforceIf(is_next.Not())
                gap = cumulative[j] - cumulative[i]
                model.Add(
                    scale * k * gap >= lower_pct * total_distance
                ).OnlyEnforceIf(is_next)
                model.Add(
                    scale * k * gap <= upper_pct * total_distance
                ).OnlyEnforceIf(is_next)

        first_flags = {
            i: add_reified_equal(model, ranks[i], 0, f"major_{i}_is_first")
            for i in major_indices
        }
        last_flags = {
            i: add_reified_equal(model, ranks[i], k - 1, f"major_{i}_is_last")
            for i in major_indices
        }
        for i in major_indices:
            for j in major_indices:
                if i == j:
                    continue
                is_wrap = model.NewBoolVar(f"major_{i}_wrap_to_{j}")
                model.AddBoolAnd([last_flags[i], first_flags[j]]).OnlyEnforceIf(is_wrap)
                model.AddBoolOr(
                    [last_flags[i].Not(), first_flags[j].Not()]
                ).OnlyEnforceIf(is_wrap.Not())
                wrap_gap = total_distance - cumulative[i] + cumulative[j]
                model.Add(
                    scale * k * wrap_gap >= lower_pct * total_distance
                ).OnlyEnforceIf(is_wrap)
                model.Add(
                    scale * k * wrap_gap <= upper_pct * total_distance
                ).OnlyEnforceIf(is_wrap)

    progress("CP-SAT model construction complete.", started_at)
    return model, x, total_distance, cumulative


# ---------------------------------------------------------------------------
# Solve progress callback and result extraction
# ---------------------------------------------------------------------------


class IncumbentPrinter(cp_model.CpSolverSolutionCallback):
    def __init__(self, started_at: float):
        super().__init__()
        self.started_at = started_at
        self.solution_number = 0

    def on_solution_callback(self) -> None:
        self.solution_number += 1
        objective_km = self.ObjectiveValue() / 1000.0
        bound_km = self.BestObjectiveBound() / 1000.0
        gap = max(0.0, (objective_km - bound_km) / objective_km * 100.0) if objective_km else 0.0
        progress(
            f"CP-SAT incumbent #{self.solution_number}: {objective_km:.3f} km; "
            f"bound={bound_km:.3f} km; gap={gap:.4f}%; "
            f"branches={self.NumBranches():,}; conflicts={self.NumConflicts():,}.",
            self.started_at,
        )


def extract_route(solver, x, n: int, start_index: int) -> List[int]:
    successor: Dict[int, int] = {}
    for (i, j), var in x.items():
        if solver.BooleanValue(var):
            if i in successor:
                raise RuntimeError(f"Solver returned multiple successors for city index {i}.")
            successor[i] = j

    route = [start_index]
    current = start_index
    for _ in range(n):
        if current not in successor:
            raise RuntimeError(f"Missing successor for city index {current}.")
        current = successor[current]
        if current == start_index:
            break
        route.append(current)

    if len(route) != n or current != start_index:
        raise RuntimeError(
            f"Extracted route is not one Hamiltonian cycle: visited {len(route)} of {n} cities."
        )
    return route


def write_heuristic_output(
    output_dir: Path,
    cities: pd.DataFrame,
    route: Sequence[int],
    distances_m: np.ndarray,
    spacing_report: Dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    names = cities["name"].tolist()
    rows = []
    cumulative_m = 0
    for seq, city_idx in enumerate(route):
        prev = route[seq - 1] if seq > 0 else None
        incoming_m = int(distances_m[prev, city_idx]) if prev is not None else 0
        if prev is not None:
            cumulative_m += incoming_m
        rows.append(
            {
                "sequence": seq + 1,
                "city": names[city_idx],
                "previous_city": names[prev] if prev is not None else "",
                "leg_from_previous_km": incoming_m / 1000.0,
                "cumulative_from_start_km": cumulative_m / 1000.0,
            }
        )
    pd.DataFrame(rows).to_csv(
        output_dir / "heuristic_route.csv", index=False, encoding="utf-8-sig"
    )
    (output_dir / "heuristic_summary.json").write_text(
        json.dumps(
            {
                "total_distance_km": int(spacing_report["total_m"]) / 1000.0,
                "major_spacing_feasible": bool(spacing_report["feasible"]),
                "max_abs_major_gap_deviation_percent": spacing_report[
                    "max_abs_deviation_percent"
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def write_outputs(
    output_dir: Path,
    cities: pd.DataFrame,
    distances_m: np.ndarray,
    route: Sequence[int],
    major_indices: Sequence[int],
    total_distance_m: int,
    status_name: str,
    best_bound_m: float,
    wall_time_s: float,
    spacing_tolerance: float,
    population_threshold: int,
    start_city: str,
    model_build_seconds: float,
    heuristic_distance_m: Optional[int],
    hint_used: bool,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    route_names = cities["name"].tolist()
    populations = cities["population_int"].tolist()

    rows = []
    cumulative_m = 0
    for seq, city_idx in enumerate(route):
        if seq == 0:
            incoming_m = 0
            previous_name = ""
        else:
            prev_idx = route[seq - 1]
            incoming_m = int(distances_m[prev_idx, city_idx])
            previous_name = route_names[prev_idx]
            cumulative_m += incoming_m
        rows.append(
            {
                "sequence": seq + 1,
                "city": route_names[city_idx],
                "population": populations[city_idx],
                "major_city": populations[city_idx] > population_threshold,
                "previous_city": previous_name,
                "leg_from_previous_km": incoming_m / 1000.0,
                "cumulative_from_start_km": cumulative_m / 1000.0,
            }
        )

    closing_m = int(distances_m[route[-1], route[0]])
    route_df = pd.DataFrame(rows)
    route_df.to_csv(output_dir / "route.csv", index=False, encoding="utf-8-sig")

    major_set = set(major_indices)
    majors_in_route = [idx for idx in route if idx in major_set]
    cumulative_at: Dict[int, int] = {}
    running = 0
    for pos, idx in enumerate(route):
        cumulative_at[idx] = running
        nxt = route[(pos + 1) % len(route)]
        running += int(distances_m[idx, nxt])
    total_from_legs = running

    major_gaps = []
    if majors_in_route:
        ideal_m = total_from_legs / len(majors_in_route)
        for pos, city_idx in enumerate(majors_in_route):
            next_idx = majors_in_route[(pos + 1) % len(majors_in_route)]
            gap_m = (cumulative_at[next_idx] - cumulative_at[city_idx]) % total_from_legs
            major_gaps.append(
                {
                    "from": route_names[city_idx],
                    "to": route_names[next_idx],
                    "distance_km": gap_m / 1000.0,
                    "ideal_distance_km": ideal_m / 1000.0,
                    "deviation_percent": (gap_m / ideal_m - 1.0) * 100.0 if ideal_m else 0.0,
                }
            )

    bound = float(best_bound_m)
    relative_gap = (
        max(0.0, (total_distance_m - bound) / total_distance_m)
        if total_distance_m
        else 0.0
    )
    summary = {
        "status": status_name,
        "start_city": start_city,
        "number_of_cities": len(route),
        "population_threshold_exclusive": population_threshold,
        "number_of_major_cities": len(major_indices),
        "spacing_tolerance_percent": spacing_tolerance * 100.0,
        "total_distance_km": total_distance_m / 1000.0,
        "closing_leg_km": closing_m / 1000.0,
        "best_bound_km": bound / 1000.0,
        "relative_gap_percent": relative_gap * 100.0,
        "wall_time_seconds": wall_time_s,
        "model_build_seconds": model_build_seconds,
        "heuristic_distance_km": (
            heuristic_distance_m / 1000.0 if heuristic_distance_m is not None else None
        ),
        "heuristic_hint_used": hint_used,
        "major_city_gaps": major_gaps,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    started_at = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Solve the directed road-TSP with OR-Tools CP-SAT."
    )
    parser.add_argument("--cities", type=Path, default=Path("cities_snapped.csv"))
    parser.add_argument("--distances", type=Path, default=Path("dist_km.npy"))
    parser.add_argument("--output", type=Path, default=Path("tsp_output"))
    parser.add_argument(
        "--start-city",
        type=str,
        default=None,
        help="City at which to display/start the cycle. Defaults to first CSV row.",
    )
    parser.add_argument(
        "--population-threshold",
        type=int,
        default=50000,
        help="A major city has population strictly greater than this value.",
    )
    parser.add_argument(
        "--spacing-tolerance",
        type=float,
        default=0.20,
        help="Allowed relative deviation of each major-city gap from mean gap; default 0.20.",
    )
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--heuristic-starts",
        type=int,
        default=16,
        help="Number of randomized Nearest-Neighbor starting tours (default: 16).",
    )
    parser.add_argument(
        "--nn-candidates",
        type=int,
        default=3,
        help="Randomize among this many nearest unvisited cities (default: 3).",
    )
    parser.add_argument(
        "--two-opt-passes",
        type=int,
        default=50,
        help="Maximum ATSP 2-opt improvement passes per NN heuristic tour.",
    )
    parser.add_argument(
        "--spacing-repair-iterations",
        type=int,
        default=20000,
        help="Maximum penalized 2-opt moves used to find a spacing-feasible warm start.",
    )
    parser.add_argument(
        "--spacing-penalty-weight",
        type=float,
        default=30.0,
        help="Penalty multiplier for major-city spacing violations during warm-start repair.",
    )
    parser.add_argument(
        "--feasible-two-opt-passes",
        type=int,
        default=50,
        help="ATSP 2-opt passes accepted only when major-city spacing stays feasible.",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--no-heuristic",
        action="store_true",
        help="Skip NN + ATSP 2-opt and do not provide a CP-SAT solution hint.",
    )
    parser.add_argument(
        "--quiet-search",
        dest="log_search",
        action="store_false",
        help="Hide OR-Tools presolve/search logs (stage messages remain enabled).",
    )
    parser.add_argument(
        "--log-search",
        dest="log_search",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(log_search=True)
    parser.add_argument(
        "--no-major-spacing",
        action="store_true",
        help="Solve the ordinary road TSP without major-city spacing constraints.",
    )
    args = parser.parse_args()

    if not 0.0 <= args.spacing_tolerance < 1.0:
        parser.error("--spacing-tolerance must be in the range [0, 1).")
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive.")
    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    if args.heuristic_starts < 1:
        parser.error("--heuristic-starts must be at least 1.")
    if args.nn_candidates < 1:
        parser.error("--nn-candidates must be at least 1.")
    if args.two_opt_passes < 0:
        parser.error("--two-opt-passes must be non-negative.")
    if args.spacing_repair_iterations < 0:
        parser.error("--spacing-repair-iterations must be non-negative.")
    if args.spacing_penalty_weight <= 0:
        parser.error("--spacing-penalty-weight must be positive.")
    if args.feasible_two_opt_passes < 0:
        parser.error("--feasible-two-opt-passes must be non-negative.")

    cities, distances_m, major_indices = load_inputs(
        args.cities, args.distances, args.population_threshold, started_at
    )
    names = cities["name"].tolist()
    if args.start_city is None:
        start_index = 0
    else:
        try:
            start_index = names.index(args.start_city)
        except ValueError:
            parser.error(f"Start city {args.start_city!r} not found in {args.cities}.")

    progress(f"Selected start city: {names[start_index]}.", started_at)
    enforce_spacing = not args.no_major_spacing and len(major_indices) >= 2
    if enforce_spacing:
        progress(
            f"Major-city spacing enabled: +/-{args.spacing_tolerance * 100:.1f}% "
            "of the average along-route gap.",
            started_at,
        )
    else:
        progress("Major-city spacing is disabled (or fewer than 2 major cities).", started_at)

    heuristic_result: Optional[Dict[str, object]] = None
    if not args.no_heuristic:
        heuristic_result = build_heuristic_seed(
            distances_m=distances_m,
            major_indices=major_indices,
            start_index=start_index,
            spacing_tolerance=args.spacing_tolerance,
            enforce_spacing=enforce_spacing,
            number_of_starts=args.heuristic_starts,
            candidate_pool=args.nn_candidates,
            two_opt_passes=args.two_opt_passes,
            spacing_repair_iterations=args.spacing_repair_iterations,
            feasible_two_opt_passes=args.feasible_two_opt_passes,
            spacing_penalty_weight=args.spacing_penalty_weight,
            random_seed=args.random_seed,
            started_at=started_at,
        )
        write_heuristic_output(
            args.output,
            cities,
            heuristic_result["route"],
            distances_m,
            heuristic_result["spacing"],
        )
        progress(
            f"Saved heuristic route for inspection: {args.output / 'heuristic_route.csv'}",
            started_at,
        )

    model_build_started = time.perf_counter()
    model, x, total_var, cumulative = build_model(
        distances_m=distances_m,
        major_indices=major_indices,
        start_index=start_index,
        spacing_tolerance=args.spacing_tolerance,
        enforce_major_spacing=enforce_spacing,
        started_at=started_at,
    )
    model_build_seconds = time.perf_counter() - model_build_started

    hint_used = False
    if heuristic_result is not None and bool(heuristic_result["hint_usable"]):
        progress("Adding feasible NN + ATSP 2-opt solution hint to CP-SAT...", started_at)
        add_route_hint(
            model,
            x,
            total_var,
            cumulative,
            heuristic_result["route"],
            distances_m,
        )
        hint_used = True
        progress("Feasible solution hint added.", started_at)
    elif heuristic_result is not None:
        progress(
            "No heuristic tour satisfied the major-city spacing constraint; "
            "skipping AddHint rather than supplying an infeasible hint.",
            started_at,
        )

    validation_error = model.Validate()
    if validation_error:
        raise RuntimeError(f"CP-SAT model validation failed: {validation_error}")
    progress(
        f"Model validated. Build time: {model_build_seconds:.2f}s. "
        f"Starting CP-SAT with {args.workers} workers and "
        f"{args.time_limit:g}s limit...",
        started_at,
    )

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = args.time_limit
    solver.parameters.num_search_workers = args.workers
    solver.parameters.log_search_progress = args.log_search

    callback = IncumbentPrinter(started_at)
    solve_started = time.perf_counter()
    status = solver.Solve(model, callback)
    solve_elapsed = time.perf_counter() - solve_started
    status_name = solver.StatusName(status)

    progress(
        f"CP-SAT finished: {status_name}; solver wall time={solver.WallTime():.2f}s; "
        f"elapsed solve call={solve_elapsed:.2f}s.",
        started_at,
    )
    progress(
        f"Search statistics: branches={solver.NumBranches():,}; "
        f"conflicts={solver.NumConflicts():,}; "
        f"solutions={callback.solution_number}.",
        started_at,
    )

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        progress("No feasible route was found under the current constraints.", started_at)
        if enforce_spacing:
            progress(
                "Try a larger --spacing-tolerance (e.g. 0.30 or 0.40), "
                "or run with --no-major-spacing to diagnose the base TSP.",
                started_at,
            )
        return 2 if status == cp_model.INFEASIBLE else 1

    route = extract_route(solver, x, len(cities), start_index)
    total_m = int(round(solver.Value(total_var)))
    heuristic_distance_m = (
        int(heuristic_result["distance_m"]) if heuristic_result is not None else None
    )
    summary = write_outputs(
        output_dir=args.output,
        cities=cities,
        distances_m=distances_m,
        route=route,
        major_indices=major_indices,
        total_distance_m=total_m,
        status_name=status_name,
        best_bound_m=solver.BestObjectiveBound(),
        wall_time_s=solver.WallTime(),
        spacing_tolerance=args.spacing_tolerance,
        population_threshold=args.population_threshold,
        start_city=names[start_index],
        model_build_seconds=model_build_seconds,
        heuristic_distance_m=heuristic_distance_m,
        hint_used=hint_used,
    )

    progress(f"Optimal/feasible route length: {summary['total_distance_km']:.3f} km.", started_at)
    progress(f"Best bound: {summary['best_bound_km']:.3f} km.", started_at)
    progress(f"Relative optimality gap: {summary['relative_gap_percent']:.4f}%.", started_at)
    progress(f"Saved: {args.output / 'route.csv'}", started_at)
    progress(f"Saved: {args.output / 'summary.json'}", started_at)
    if status == cp_model.FEASIBLE:
        progress("FEASIBLE: a valid route was found, but optimality was NOT proven.", started_at)
    else:
        progress("OPTIMAL: optimality proven for the encoded model and input data.", started_at)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"Input error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
