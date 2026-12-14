"""LCZ Generator 도시의 장 위치에서 So2Sat 과 같은 조건(2017 9-11월 L1C, 맑은 날 위)으로 sen2 조각 만들기."""
import sys, warnings, numpy as np, pandas as pd, ee
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings("ignore")
ee.Initialize(project="YOUR_GEE_PROJECT")
ee.data.setDeadline(120000)   # 요청마다 2분 제한, 넘으면 재시도
CITY = sys.argv[1]
NAME = sys.argv[2] if len(sys.argv) > 2 else CITY
OUT = "/mnt/c/정우/수업/26-2/[GGS.50060]기후와 지속가능성을 위한 인공지능 및 프로그래밍/Final/new_cities_cand/"
P = pd.read_csv(f"/home/woo/GGS50060/lcz_generator/patches_cand/{CITY}_patches.csv")
EPSG = int(P.epsg.iloc[0]); CRS = f"EPSG:{EPSG}"
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
x0, x1, y0, y1 = P.ul_x.min(), P.ul_x.max() + 320, P.ul_y.min() - 320, P.ul_y.max()
ROI = ee.Geometry.Rectangle([x0, y0, x1, y1], proj=CRS, geodesic=False)

col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(ROI).filterDate("2017-09-01", "2017-12-01")
def cloudfrac(im):
    qa = im.select("QA60"); cl = qa.bitwiseAnd(1 << 10).Or(qa.bitwiseAnd(1 << 11)).gt(0)
    cov = im.select("B2").mask().reduceRegion(ee.Reducer.mean(), ROI, 600, maxPixels=1e9, tileScale=4).get("B2")
    return im.set("cf", cl.reduceRegion(ee.Reducer.mean(), ROI, 600, maxPixels=1e9, tileScale=4).get("QA60"), "cov", cov)
ids = col.aggregate_array("system:index").getInfo()
import time
rows = []
for i in ids:                                      # 영상 하나씩 (동시 계산 한도 피하기)
    im = cloudfrac(col.filter(ee.Filter.eq("system:index", i)).first())
    for t in range(10):
        try:
            v = ee.Dictionary(dict(cf=im.get("cf"), cov=im.get("cov"))).getInfo(); break
        except Exception as ex:
            print("retry info", i, str(ex)[:80], flush=True); time.sleep(20)
    rows.append(dict(id=i, **v))
info = pd.DataFrame(rows).dropna()
cf_map = ee.Dictionary(dict(zip(info.id, info.cf.astype(float))))
col = col.filter(ee.Filter.inList("system:index", list(info.id))).map(lambda im: im.set("cf", cf_map.get(im.get("system:index"))))
info["date"] = info.id.str[:8]
print(info.sort_values("cf").head(10).round(3).to_string(index=False), flush=True)

def prep(im):
    qa = im.select("QA60"); clear = qa.bitwiseAnd(1 << 10).Or(qa.bitwiseAnd(1 << 11)).eq(0)
    return im.select(BANDS + ["QA60"]).resample("bicubic").updateMask(clear)
best = col.sort("cf", False)                      # 구름 많은 것 먼저 → 맑은 영상이 맨 위
masked = best.map(prep).mosaic()
fallback = col.sort("cf", True).map(lambda i: i.select(BANDS + ["QA60"]).resample("bicubic")).mosaic()   # 구름 아래도 빈칸 없게
img = ee.ImageCollection([fallback, masked]).mosaic()
date_img = ee.ImageCollection(best.map(lambda im: prep(im).select("B2").multiply(0).add(ee.Number.parse(ee.String(im.get("system:index")).slice(0, 8))).rename("date").toInt())).mosaic()
img = img.addBands(date_img.unmask(0))

BS = 16                                            # 블록 = 16x16 장 = 512x512 픽셀
P["bx"] = ((P.ul_x - x0) // (320*BS)).astype(int); P["by"] = ((y1 - P.ul_y) // (320*BS)).astype(int)
def get_block(key):
    bx, by = key
    ulx, uly = x0 + bx*320*BS, y1 - by*320*BS
    req = {"expression": img, "fileFormat": "NUMPY_NDARRAY", "bandIds": BANDS + ["QA60", "date"],
           "grid": {"dimensions": {"width": 32*BS, "height": 32*BS},
                    "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": ulx, "shearY": 0, "scaleY": -10, "translateY": uly},
                    "crsCode": CRS}}
    for t in range(5):
        try:
            a = ee.data.computePixels(req); break
        except Exception as ex:
            print("retry", key, str(ex)[:150], flush=True); __import__("time").sleep(20)
    return key, ulx, uly, a
X = np.zeros((len(P), 32, 32, 10), np.float32); QA = np.zeros(len(P), np.float32); DT = np.zeros(len(P), np.int64)
keys = sorted(set(zip(P.bx, P.by)))
print(len(P), "patches in", len(keys), "blocks", flush=True)
with ThreadPoolExecutor(6) as ex:
    for n, (key, ulx, uly, a) in enumerate(ex.map(get_block, keys)):
        arr = np.stack([a[b] for b in BANDS], -1).astype(np.float32) / 10000
        for idx in np.where((P.bx == key[0]) & (P.by == key[1]))[0]:
            r = int((uly - P.ul_y.iloc[idx]) // 10); c = int((P.ul_x.iloc[idx] - ulx) // 10)
            X[idx] = arr[r:r+32, c:c+32]
            QA[idx] = (a["QA60"][r:r+32, c:c+32] > 0).mean(); d = a["date"][r:r+32, c:c+32]; DT[idx] = np.bincount(d.ravel()).argmax() if d.max() < 1e6 else pd.Series(d.ravel()).mode()[0]
        if n % 10 == 0: print("block", n, "/", len(keys), flush=True)
import os; os.makedirs(OUT, exist_ok=True)
np.save(OUT + f"{NAME}_sen2.npy", np.round(X * 10000).astype(np.uint16))  # C: 공간 절약: 원래 정수값(DN) 그대로, 읽을 때 /10000
P["city"] = NAME
P2 = P[["city", "epsg", "ul_x", "ul_y", "lcz", "label"]].copy(); P2["cloud_frac"] = QA; P2["date"] = DT
P2.to_csv(OUT + f"{NAME}_patches.csv", index=False, encoding="utf-8-sig")
info.sort_values("cf").to_csv(OUT + f"{NAME}_scenes_2017SON.csv", index=False)
print("saved", X.shape, "band mean", X.mean((0, 1, 2)).round(4).tolist(), "cloudy patches", (QA > 0.1).sum(), flush=True)
print(P2.date.value_counts().head(5).to_dict())
