import sys
import osmium
import pandas as pd


class Places(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = []

    def node(self, n):
        place = n.tags.get("place")
        if place in ("city", "town") and n.tags.get("name"):
            self.rows.append({
                "name": n.tags.get("name"),
                "name_en": n.tags.get("name:en", ""),
                "place": place,
                "lat": n.location.lat,
                "lon": n.location.lon,
                "population": n.tags.get("population", ""),
                "wikidata": n.tags.get("wikidata", ""),
            })


if __name__ == "__main__":
    pbf = sys.argv[1]
    h = Places()
    h.apply_file(pbf) 
    df = pd.DataFrame(h.rows).sort_values("name").reset_index(drop=True)
    df.to_csv("places_raw.csv", index=False)
    print(f"found {len(df)} objects place=city/town -> places_raw.csv")
    print("Expecting 141 city.")
