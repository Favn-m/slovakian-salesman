#!/usr/bin/env python3
"""Solve the Slovakia 141-city road TSP with OR-Tools CP-SAT.

Inputs:
  cities_snapped.csv  - one row per city, in the same order as dist_km.npy
  dist_km.npy        - directed road distances in kilometres (141 x 141)

The model uses AddCircuit for one Hamiltonian circuit. Large-city spacing is
modelled along the route's cumulative road distance: every gap between
consecutive cities above the population threshold (including the wrap-around
gap) must be within +/- spacing_tolerance of total_distance / number_of_major_cities.

Example:
  python tsp_cpsat_solver.py --time-limit 600 --workers 8 \
      --start-city "Bratislava" --spacing-tolerance 0.20

Requires: numpy, pandas, ortools
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model


def parse_population(value: object) -> int:
    """Parse population values such as 432801 or '9 208'."""
    cleaned = re.sub(r"\s+", "", str(value))
    if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
        raise ValueError(f"Missing/invalid population value: {value!r}")
    # Population is an integer; tolerate CSV values represented as 432801.0.
    return int(float(cleaned.replace(",", ".")))


def load_inputs(
    csv_path: Path,
    matrix_path: Path,
    population_threshold: int,
) -> Tuple[pd.DataFrame, np.ndarray, List[int]]:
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

    # AddCircuit is directed, so asymmetric distances are supported.
    distances_m = np.rint(distances_km * 1000.0).astype(np.int64)
    off_diagonal = ~np.eye(n, dtype=bool)
    if (distances_m[off_diagonal] <= 0).any():
        raise ValueError(
            "Every off-diagonal distance must be positive after rounding to metres."
        )

    major_indices = [i for i, p in enumerate(populations) if p > population_threshold]
    return cities, distances_m, major_indices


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
    enforce_major_spacing: bool = True,
):
    n = int(distances_m.shape[0])
    max_edge = int(distances_m.max())
    max_total = n * max_edge
    k = len(major_indices)

    model = cp_model.CpModel()

    # x[i, j] == 1 means the route travels directly from city i to city j.
    x: Dict[Tuple[int, int], cp_model.IntVar] = {}
    arcs = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            var = model.NewBoolVar(f"x_{i}_{j}")
            x[i, j] = var
            arcs.append((i, j, var))

    # One directed Hamiltonian circuit through every city.
    model.AddCircuit(arcs)

    # Total route length in integer metres.
    total_distance = model.NewIntVar(1, max_total, "total_distance_m")
    model.Add(
        total_distance
        == sum(int(distances_m[i, j]) * x[i, j] for i, j in x)
    )
    model.Minimize(total_distance)

    # Cumulative distance from the chosen start city. The closing arc back to
    # the start defines the full cycle length.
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

    # Large-city spacing. Major cities are sorted by their cumulative route
    # distance. Rank r[i] is the number of other major cities occurring before i.
    spacing_enabled = enforce_major_spacing and k >= 2
    if spacing_enabled:
        ranks = {}
        before = {}
        for a_pos, a in enumerate(major_indices):
            for b in major_indices[a_pos + 1 :]:
                b_ab = model.NewBoolVar(f"major_{a}_before_{b}")
                b_ba = model.NewBoolVar(f"major_{b}_before_{a}")
                before[a, b] = b_ab
                before[b, a] = b_ba
                # Exactly one of the two orderings is true. Cumulative route
                # distances are distinct because all road legs are positive.
                model.Add(b_ab + b_ba == 1)
                model.Add(cumulative[a] < cumulative[b]).OnlyEnforceIf(b_ab)
                model.Add(cumulative[a] > cumulative[b]).OnlyEnforceIf(b_ba)

        for city in major_indices:
            rank = model.NewIntVar(0, k - 1, f"major_rank_{city}")
            earlier = [before[other, city] for other in major_indices if other != city]
            model.Add(rank == sum(earlier))
            ranks[city] = rank

        # Consecutive major cities in route order.
        # If rank[j] = rank[i] + 1, their along-route gap must be in range.
        # For tolerance t, this means:
        #   (1-t) * total/k <= gap <= (1+t) * total/k.
        # Multiply by 100*k to keep the constraints integral.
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
                model.Add(scale * k * gap >= lower_pct * total_distance).OnlyEnforceIf(is_next)
                model.Add(scale * k * gap <= upper_pct * total_distance).OnlyEnforceIf(is_next)

        # The wrap-around gap from the last major city back to the first.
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
                model.Add(scale * k * wrap_gap >= lower_pct * total_distance).OnlyEnforceIf(is_wrap)
                model.Add(scale * k * wrap_gap <= upper_pct * total_distance).OnlyEnforceIf(is_wrap)

    return model, x, total_distance, cumulative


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
):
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

    # Calculate major-city gaps in the order they appear in the solved cycle.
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
    relative_gap = max(0.0, (total_distance_m - bound) / total_distance_m) if total_distance_m else 0.0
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
        "major_city_gaps": major_gaps,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="CP-SAT road TSP solver for Slovakia's cities.")
    parser.add_argument("--cities", type=Path, default=Path("cities_snapped.csv"))
    parser.add_argument("--distances", type=Path, default=Path("dist_km.npy"))
    parser.add_argument("--output", type=Path, default=Path("tsp_output"))
    parser.add_argument("--start-city", type=str, default=None,
                        help="City at which to display/start the cycle. Defaults to first CSV row.")
    parser.add_argument("--population-threshold", type=int, default=50000,
                        help="A major city has population strictly greater than this value.")
    parser.add_argument("--spacing-tolerance", type=float, default=0.20,
                        help="Allowed relative deviation of each major-city gap from mean gap; default 0.20 (20%%).")
    parser.add_argument("--time-limit", type=float, default=300.0,
                        help="Solver time limit in seconds.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-search", action="store_true")
    parser.add_argument("--no-major-spacing", action="store_true",
                        help="Solve the ordinary road TSP without the major-city spacing constraints.")
    args = parser.parse_args()

    if not 0.0 <= args.spacing_tolerance < 1.0:
        parser.error("--spacing-tolerance must be in the range [0, 1).")
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive.")
    if args.workers < 1:
        parser.error("--workers must be at least 1.")

    cities, distances_m, major_indices = load_inputs(
        args.cities, args.distances, args.population_threshold
    )
    names = cities["name"].tolist()
    if args.start_city is None:
        start_index = 0  # Fixing a start breaks rotational symmetry; it does not change the cycle.
    else:
        try:
            start_index = names.index(args.start_city)
        except ValueError:
            parser.error(f"Start city {args.start_city!r} not found in {args.cities}.")

    print(f"Loaded {len(cities)} cities and a {len(cities)}x{len(cities)} directed distance matrix.")
    print(f"Major cities (> {args.population_threshold}): {len(major_indices)}")
    print(f"Start city: {names[start_index]}")
    if not args.no_major_spacing:
        print(f"Major-city spacing: +/- {args.spacing_tolerance * 100:.1f}% of the mean gap")

    model, x, total_var, cumulative = build_model(
        distances_m=distances_m,
        major_indices=major_indices,
        start_index=start_index,
        spacing_tolerance=args.spacing_tolerance,
        enforce_major_spacing=not args.no_major_spacing,
    )

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = args.time_limit
    solver.parameters.num_search_workers = args.workers
    solver.parameters.log_search_progress = args.log_search

    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    print(f"\nStatus: {status_name}")
    print(f"Wall time: {solver.WallTime():.2f}s")

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print("No feasible route was found under the current constraints.")
        if not args.no_major_spacing:
            print("Try a larger --spacing-tolerance (e.g. 0.30 or 0.40), or --no-major-spacing.")
        return 2 if status == cp_model.INFEASIBLE else 1

    route = extract_route(solver, x, len(cities), start_index)
    total_m = int(round(solver.Value(total_var)))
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
    )

    print(f"Total distance: {summary['total_distance_km']:.3f} km")
    print(f"Best bound: {summary['best_bound_km']:.3f} km")
    print(f"Relative optimality gap: {summary['relative_gap_percent']:.4f}%")
    print(f"Route: {' -> '.join(names[i] for i in route)} -> {names[start_index]}")
    print(f"\nSaved: {args.output / 'route.csv'}")
    print(f"Saved: {args.output / 'summary.json'}")
    if status == cp_model.FEASIBLE:
        print("NOTE: A feasible route was found, but optimality has NOT been proven.")
    else:
        print("Optimality proven for the encoded model and input data.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        raise SystemExit(1)
