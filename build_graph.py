
import math
import sys

import numpy as np
import osmium
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

ROAD_TYPES = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
    "tertiary", "tertiary_link", "unclassified", "residential", "living_street",
}
ONEWAY_BY_DEFAULT = {"motorway", "motorway_link"}


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class RoadHandler(osmium.SimpleHandler):

    def __init__(self):
        super().__init__()
        self.idx = {}            # osm node id
        self.lat, self.lon = [], []
        self.src, self.dst, self.w = [], [], []

    def _node(self, n):
        i = self.idx.get(n.ref)
        if i is None:
            i = len(self.lat)
            self.idx[n.ref] = i
            self.lat.append(n.location.lat)
            self.lon.append(n.location.lon)
        return i

    def way(self, w):
        hw = w.tags.get("highway")
        if hw not in ROAD_TYPES:
            return
        if w.tags.get("access") in ("no", "private") or w.tags.get("motor_vehicle") in ("no", "private"):
            return
        ow = w.tags.get("oneway")
        if ow is None:
            if hw in ONEWAY_BY_DEFAULT or w.tags.get("junction") == "roundabout":
                ow = "yes"
            else:
                ow = "no"
        fwd = ow in ("yes", "true", "1")
        rev = ow == "-1"

        prev = None
        for n in w.nodes:
            if not n.location.valid():
                prev = None
                continue
            cur = self._node(n)
            if prev is not None and prev != cur:
                d = haversine_m(self.lat[prev], self.lon[prev], self.lat[cur], self.lon[cur])
                if not rev:
                    self._edge(prev, cur, d)
                if not fwd:
                    self._edge(cur, prev, d)
            prev = cur

    def _edge(self, a, b, d):
        self.src.append(a)
        self.dst.append(b)
        self.w.append(d)


def main(pbf, cities_csv):
    cities = pd.read_csv(cities_csv)
    print(f"cities in input graph: {len(cities)}")

    h = RoadHandler()
    h.apply_file(pbf, locations=True, idx="flex_mem")
    n = len(h.lat)
    print(f"verticies: {n:,}, edges: {len(h.src):,}")

    e = pd.DataFrame({"s": h.src, "d": h.dst, "w": h.w}).groupby(["s", "d"], as_index=False).min()
    G = csr_matrix((e["w"].values, (e["s"].values, e["d"].values)), shape=(n, n))
    lat = np.asarray(h.lat)
    lon = np.asarray(h.lon)

    _, lab = connected_components(G, directed=True, connection="strong")
    big = np.argmax(np.bincount(lab))
    keep = np.where(lab == big)[0]
    remap = -np.ones(n, dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    G = G[keep][:, keep].tocsr()
    lat, lon = lat[keep], lon[keep]
    print(f"after the filter: {len(keep):,} verticies ({len(keep) / n:.1%})")

    lat0 = float(np.mean(lat))
    kx = 111_320.0 * math.cos(math.radians(lat0))
    ky = 110_540.0
    tree = cKDTree(np.c_[lon * kx, lat * ky])
    snap_m, node = tree.query(np.c_[cities["lon"].values * kx, cities["lat"].values * ky])
    cities["node"] = node
    cities["snap_m"] = snap_m.round(1)
    far = cities[cities["snap_m"] > 1500]
    if len(far):
        print("City is very far from the road")
        print(far[["name", "snap_m"]].to_string(index=False))
    if cities["node"].duplicated().any():
        print("Multiple cities are routed to the same vertex")
        print(cities[cities["node"].duplicated(keep=False)][["name", "node"]].to_string(index=False))

    k = len(cities)
    D = np.empty((k, k))
    nodes = cities["node"].values
    B = 8
    for a in range(0, k, B):
        part = dijkstra(G, directed=True, indices=nodes[a:a + B])
        D[a:a + B, :] = part[:, nodes] / 1000.0
        print(f"  dijkstra {min(a + B, k)}/{k}", end="\r")
    print()

    assert np.isfinite(D).all(), "There are unreachable city pairs"
    straight = np.array([[haversine_m(a.lat, a.lon, b.lat, b.lon) / 1000 for b in cities.itertuples()]
                         for a in cities.itertuples()])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = D / straight
    off = ~np.eye(k, dtype=bool)
    print(f"road / straight: min={np.nanmin(ratio[off]):.2f}, "
          f"median={np.nanmedian(ratio[off]):.2f}, max={np.nanmax(ratio[off]):.2f}  (must be >= 1)")
    print(f"max assymetry |D_ij - D_ji| = {np.abs(D - D.T).max():.2f} km")

    np.save("dist_km.npy", D)
    cities.to_csv("cities_snapped.csv", index=False)
    save_npz("road_graph.npz", G)
    np.save("road_nodes.npy", np.c_[lat, lon])
    print("done: dist_km.npy, cities_snapped.csv, road_graph.npz, road_nodes.npy")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
