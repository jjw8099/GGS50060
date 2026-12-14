"""도시별 밤 온도 편차 지도(fields/<city>.npz) → 칸마다 32x32 (10 m) 입력 채널. hgt 와 같은 꼴 (N,32,32,1).
지도 밖이거나 맑은 장면 3개 미만인 화소, 지도가 없는 도시(고위도 등)는 0 (= 그 도시 밤 중앙값과 같음)."""
import os, h5py, numpy as np, pandas as pd
from scipy.ndimage import map_coordinates
from pyproj import Transformer
OUT = "/home/woo/GGS50060/night_prep"; os.makedirs(OUT, exist_ok=True)
g = (np.arange(32) + .5) * 10
rep = []
for s in ["training", "validation", "testing"]:
    f = h5py.File(f"geo/{s}_geo.h5"); C = f["city"][:].astype(str); T = f["tfw"][:]; E = f["epsg"][:, 0]
    A = np.zeros((len(C), 32, 32, 1), np.float16)
    for c in np.unique(C):
        fn = f"gee/night/fields/{c}.npz"; m = np.where(C == c)[0]
        if not os.path.exists(fn): rep.append(dict(split=s, city=c, n=len(m), has=False, valid=0.0)); continue
        z = np.load(fn); F = np.nan_to_num(z["field"], nan=0.0); V = np.isfinite(z["field"]).astype(np.float32)
        x0, y1, R, ep = float(z["x0"]), float(z["y1"]), float(z["res"]), int(z["epsg"])
        val = []
        for i in m:
            xx, yy = np.meshgrid(T[i, 4] + g, T[i, 5] - g)
            if E[i] != ep: xx, yy = Transformer.from_crs(int(E[i]), ep, always_xy=True).transform(xx, yy)
            r, cc = (y1 - yy) / R - .5, (xx - x0) / R - .5
            A[i, :, :, 0] = map_coordinates(F, [r, cc], order=1, mode="constant", cval=0.0)
            val.append(map_coordinates(V, [r, cc], order=0, mode="constant", cval=0.0).mean())
        rep.append(dict(split=s, city=c, n=len(m), has=True, valid=round(float(np.mean(val)), 3)))
        print(s, c, rep[-1], flush=True)
    np.save(f"{OUT}/{s}_lst.npy", A)
pd.DataFrame(rep).to_csv(f"{OUT}/coverage.csv", index=False); print("DONE")
