"""So2Sat 모든 도시: 칸 범위(bbox) 위를 지난 ECOSTRESS L2T LSTE 밤 타일 목록 (메타자료만, 영상 받지 않음)."""
import h5py, numpy as np, pandas as pd, requests
from pyproj import Transformer
B = []
for s in ["training", "validation", "testing"]:
    f = h5py.File(f"geo/{s}_geo.h5"); c = f["city"][:].astype(str); e = f["epsg"][:, 0]; t = f["tfw"][:]
    for k in np.unique(c):
        m = c == k
        for ep in np.unique(e[m]):
            mm = m & (e == ep); tr = Transformer.from_crs(int(ep), 4326, always_xy=True)
            lo, la = tr.transform(np.r_[t[mm, 4], t[mm, 4] + 320], np.r_[t[mm, 5], t[mm, 5] - 320])
            B.append(dict(city=k, lon0=lo.min(), lon1=lo.max(), lat0=la.min(), lat1=la.max(), n=int(mm.sum())))
B = pd.DataFrame(B).groupby("city").agg(lon0=("lon0", "min"), lon1=("lon1", "max"), lat0=("lat0", "min"), lat1=("lat1", "max"), n=("n", "sum")).reset_index()
B.to_csv("gee/night/so2sat_city_bbox.csv", index=False)
U = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"; rows = []
for _, b in B.iterrows():
    sa = None
    while True:
        h = {"CMR-Search-After": sa} if sa else {}
        r = requests.get(U, params={"short_name": "ECO_L2T_LSTE", "version": "002", "page_size": 200, "day_night_flag": "night",
                                    "bounding_box": f"{b.lon0},{b.lat0},{b.lon1},{b.lat1}"}, headers=h, timeout=180)
        if r.status_code != 200: print(b.city, r.status_code); break
        its = r.json()["items"]
        for it in its:
            u = it["umm"]; t = u["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"]
            cl = [x["URL"] for x in u["RelatedUrls"] if x["URL"].startswith("https") and x["URL"].endswith("_cloud.tif")]
            if cl: rows.append(dict(city=b.city, utc=t, tile=u["GranuleUR"].split("_")[5], cloud_url=cl[0]))
        sa = r.headers.get("CMR-Search-After")
        if not sa or not its: break
    print(b.city, sum(x["city"] == b.city for x in rows), flush=True)
pd.DataFrame(rows).to_csv("gee/night/eco_tiles_night_all.csv", index=False)
