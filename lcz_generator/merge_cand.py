"""(건물형 후보 도시용, CAND 환경변수의 도시 키만) LCZ Generator: 후보 도시마다 OA>=0.7 다각형을 같은 LCZ끼리 합치고, 다른 LCZ 겹침은 빼고, So2Sat 방식(160 m 줄임, 320 m 격자)으로 장 수 세기."""
import sys, math, time, numpy as np, pandas as pd, geopandas as gpd, pyogrio
from shapely.ops import unary_union
from sklearn.cluster import DBSCAN
F, OUT, NTOP, PD = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
import os; os.makedirs(PD, exist_ok=True)
URL = "/vsicurl/https://zenodo.org/api/records/13869766/files/LCZ-Generator_training_areas_2024-10-01.gpkg/content"
LAYER = "LCZ-Generator_training_areas_2024-10-01"
po = pd.read_parquet(f"{F}/lcz_ta_polygons.parquet")
sub = po.groupby("submission_id").agg(lon=("lon", "median"), lat=("lat", "median")).reset_index()
sub["place"] = DBSCAN(eps=15/6371, min_samples=1, metric="haversine").fit_predict(np.radians(sub[["lat", "lon"]].values))
po = po.merge(sub[["submission_id", "place"]], on="submission_id")
so2 = [(52.37,4.90),(39.90,116.40),(52.52,13.40),(4.71,-74.07),(-34.60,-58.38),(30.04,31.24),(-33.92,18.42),(10.48,-66.90),(28.23,112.94),
 (41.88,-87.63),(50.94,6.96),(23.81,90.41),(37.43,118.67),(22.32,114.17),(33.68,73.05),(41.01,28.98),(35.01,135.77),(-12.05,-77.04),
 (38.72,-9.14),(51.51,-0.13),(34.05,-118.24),(40.42,-3.70),(-37.81,144.96),(45.46,9.19),(32.06,118.80),(40.71,-74.01),(41.05,-73.95),
 (48.86,2.35),(39.95,-75.17),(36.07,120.38),(14.68,121.04),(-22.91,-43.17),(41.90,12.50),(-12.97,-38.50),(-23.55,-46.63),(31.23,121.47),
 (22.54,114.06),(35.68,139.69),(49.28,-123.12),(38.91,-77.04),(30.59,114.31),(47.38,8.54),(23.13,113.26),(-6.21,106.85),(55.76,37.62),
 (19.08,72.88),(48.14,11.58),(-1.29,36.82),(37.77,-122.42),(-33.45,-70.67),(-33.87,151.21),(35.69,51.39)]
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    return 2*6371*np.arcsin(np.sqrt(np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2))
good = po[po.oa >= 0.7]
pl = good.groupby("place").agg(city=("city", lambda s: s.dropna().astype(str).str.strip().mode().iat[0]),
                               lat=("lat", "median"), lon=("lon", "median"), n_poly=("class", "size"))
pl["dist"] = np.min(np.stack([hav(pl.lat, pl.lon, a, b) for a, b in so2], 1), 1)
import unicodedata, re
key = lambda v: re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode().lower())
CAND = os.environ["CAND"].split(",")
pl["key"] = pl.city.map(key)
pl = pl[(pl.dist > 50) & pl.key.isin(CAND)].sort_values("n_poly", ascending=False).drop_duplicates("key").head(NTOP)
print(pl[["city", "lat", "lon", "n_poly"]], flush=True)
rows = []
for pid, r in pl.iterrows():
    t = time.time()
    d = good[good.place == pid]
    ids = set(d.submission_id)
    bb = (d.lon.min()-0.01, d.lat.min()-0.01, d.lon.max()+0.01, d.lat.max()+0.01)
    for k in range(3):
        try:
            g = pyogrio.read_dataframe(URL, layer=LAYER, bbox=bb, columns=["submission_id", "class", "oa"]); break
        except Exception as e:
            print("retry", r.city, e); time.sleep(5)
    g = g[g.submission_id.isin(ids) & (g.oa >= 0.7)]
    epsg = (32600 if r.lat >= 0 else 32700) + int((r.lon + 180)//6) + 1
    g = g.to_crs(epsg); g["geometry"] = g.buffer(0)
    per = g.groupby("class").geometry.apply(lambda s: unary_union(list(s)))
    cl = list(per.index)
    conf = unary_union([per[a].intersection(per[b]) for i, a in enumerate(cl) for b in cl[i+1:]])
    merged = gpd.GeoDataFrame({"class": cl}, geometry=[per[c].difference(conf) for c in cl], crs=epsg)
    inner = merged.copy(); inner["geometry"] = merged.buffer(-160); inner = inner[~inner.is_empty]
    x0, y0, x1, y1 = merged.total_bounds
    xs = np.arange(math.floor(x0/320)*320+160, x1, 320); ys = np.arange(math.floor(y0/320)*320+160, y1, 320)
    X, Y = np.meshgrid(xs, ys)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(X.ravel(), Y.ravel()), crs=epsg)
    hit = gpd.sjoin(pts, inner, predicate="within")
    c = hit.groupby("class").size()
    nm = "".join(ch for ch in str(r.city) if ch.isalnum()) or f"place{pid}"
    P = pd.DataFrame(dict(city=r.city, epsg=epsg, cx=hit.geometry.x.values, cy=hit.geometry.y.values, lcz=hit["class"].astype(int).values))
    P["ul_x"] = P.cx - 160; P["ul_y"] = P.cy + 160; P["label"] = P.lcz - 1
    P.to_csv(f"{PD}/{nm}_patches.csv", index=False, encoding="utf-8-sig")
    merged.to_file(f"{PD}/{nm}_merged.gpkg")
    ov_same = sum(per[a].area for a in cl) - merged.area.sum()  # not used for share
    rows.append(dict(도시=r.city, 위도=round(r.lat, 3), 경도=round(r.lon, 3), 제출_수=len(ids), 다각형_수=len(g),
                     합친_넓이_km2=round(merged.area.sum()/1e6, 1), 다른LCZ_겹침_km2=round(conf.area/1e6, 2),
                     장수_전체=len(hit), 장수_건물=int(c[c.index <= 10].sum()), 장수_자연=int(c[c.index > 10].sum()),
                     건물_LCZ_종류=int((c.index <= 10).sum()), 가장_많은_LCZ=int(c.idxmax()) if len(c) else None,
                     가장_많은_LCZ_장수=int(c.max()) if len(c) else 0))
    print(rows[-1], round(time.time()-t), "s", flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
