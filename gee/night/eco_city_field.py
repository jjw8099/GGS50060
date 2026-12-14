"""도시 하나의 밤 지표 온도 편차 지도 (나이로비 방식 그대로를 도시 전체 격자로).
장면 = 같은 시각 ECOSTRESS 타일 묶음. 조건: 현지 태양시 20–05시, 도시 칸 범위 격자(70 m)에서 덮인 비율 ≥ 0.8,
구름 < 5%, 결측 < 5% (덮인 범위 안). 장면 편차 = 화소 LST - 그 밤 격자 전체 중앙값.
결과 = 맑은 장면 편차의 화소별 중앙값 (장면 3개 미만 화소는 NaN). 맑은 장면 20개 모이면 멈춤 (최대 300 장면 시도).
받은 파일은 읽고 바로 지움. 사용: python eco_city_field.py <city>"""
import os, sys, subprocess, h5py, numpy as np, pandas as pd, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
city = sys.argv[1]; NMAX, TRYMAX = 20, 300
SC = f"/tmp/claude-1000/-home-woo/76df8b91-3075-4db0-b699-435d2f4a9fab/scratchpad/eco_{city}"; os.makedirs(SC, exist_ok=True)
X, Y, E = [], [], []
for s in ["training", "validation", "testing"]:
    f = h5py.File(f"geo/{s}_geo.h5"); m = f["city"][:].astype(str) == city
    if m.any(): t = f["tfw"][:][m]; X += list(t[:, 4]); Y += list(t[:, 5]); E += list(f["epsg"][:, 0][m])
X, Y, E = map(np.array, (X, Y, E)); ep = int(pd.Series(E).mode()[0]); k = E == ep
x0, x1, y0, y1 = X[k].min() - 700, X[k].max() + 320 + 700, Y[k].min() - 320 - 700, Y[k].max() + 700
R = 70.0; W, H = int(np.ceil((x1 - x0) / R)), int(np.ceil((y1 - y0) / R)); TR = from_origin(x0, y1, R, R)
PM = np.zeros((H, W), bool)   # 칸(320 m)이 있는 화소만: 덮임, 구름, 중앙값은 여기서 잼
for a_, b_ in zip(X[k], Y[k]):
    c0, r0 = int((a_ - x0) // R), int((y1 - b_) // R); PM[r0:r0 + 6, c0:c0 + 6] = True
lon_c = float(pd.read_csv("gee/night/so2sat_city_bbox.csv").set_index("city")[["lon0", "lon1"]].loc[city].mean())
T = pd.read_csv(f"gee/night/tiles_all/{city}.csv")
T["t"] = pd.to_datetime(T.utc, format="ISO8601", utc=True); h = (T.t.dt.hour + T.t.dt.minute / 60 + lon_c / 15) % 24
T = T[(h >= 20) | (h < 5)]; T["key"] = T.t.dt.floor("min")
keys = T.key.drop_duplicates().sample(frac=1, random_state=0).tolist()
def get(u, f):
    for _ in range(4):
        subprocess.run(["curl", "-s", "-n", "-L", "--max-time", "300", "-c", f"{SC}/ck", "-b", f"{SC}/ck", "-o", f, u])
        if os.path.exists(f) and open(f, "rb").read(2) in (b"II", b"MM"): return True
    return False
def warp(fn, fill, rs):
    d = np.full((H, W), fill, np.float32)
    with rasterio.open(fn) as a:
        reproject(rasterio.band(a, 1), d, dst_transform=TR, dst_crs=f"EPSG:{ep}", src_nodata=None, dst_nodata=fill, resampling=rs)
    return d
stack, meta = [], []
for n, key in enumerate(keys[:TRYMAX]):
    g = T[T.key == key]; CL = np.zeros((H, W), np.float32); LS = np.full((H, W), np.nan, np.float32)
    for u in g.cloud_url:   # 구름 먼저: 격자 안 구름 화소가 5% 넘으면 LST 안 받음 (구름 파일은 궤도 밖도 0 이라 상한만 봄)
        fc = f"{SC}/c.tif"
        if get(u, fc): CL = np.maximum(CL, np.nan_to_num(warp(fc, 0, Resampling.nearest))); os.remove(fc)
    cov, cl, ok, med = 0.0, float((CL == 1)[PM].mean()), False, np.nan
    if cl < .05:
        for u in g.cloud_url:
            fl = f"{SC}/l.tif"
            if get(u.replace("_cloud.tif", "_LST.tif"), fl):
                l = warp(fl, np.nan, Resampling.bilinear); LS = np.where(np.isnan(LS), l, LS); os.remove(fl)
        sw = ((LS > 0) | (CL == 1)) & PM
        cl = float((CL == 1)[sw].mean()) if sw.any() else 1.0
        LS[(CL == 1) | ~(LS > 0)] = np.nan
        cov = float(np.isfinite(LS[PM]).mean())   # 격자 중 쓸 수 있는 화소 비율 (나이로비의 결측 < 5% 에 해당)
        ok = cov >= .95 and cl < .05
        if ok: med = float(np.nanmedian(LS[PM])); stack.append(LS - med)
    meta.append(dict(utc=str(key), cov=round(cov, 3), cloud=round(cl, 3), used=ok, med_C=round(med - 273.15, 1) if ok else np.nan))
    print(city, n, meta[-1], len(stack), flush=True)
    if len(stack) >= NMAX: break
S = np.array(stack) if stack else np.full((1, H, W), np.nan, np.float32)
cnt = np.isfinite(S).sum(0); F = np.where(cnt >= 3, np.nanmedian(S, 0), np.nan).astype(np.float32)
np.savez_compressed(f"gee/night/fields/{city}.npz", field=F, count=cnt.astype(np.int16), x0=x0, y1=y1, res=R, epsg=ep)
pd.DataFrame(meta).to_csv(f"gee/night/fields/{city}_scenes.csv", index=False)
print(city, "DONE scenes", len(stack), "tried", len(meta), "grid", H, W, flush=True)
