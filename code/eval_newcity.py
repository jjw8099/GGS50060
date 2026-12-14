"""학습된 모델로 새 도시(LCZ Generator 라벨, So2Sat 에 없는 도시)를 예측하고 도시별 지표를 낸다.

사용: python eval_newcity.py --model MODELS/TAG --new NEW_CITIES_DIR
입력: NEW/{도시}_sen2.npy (N,32,32,10), NEW/{도시}_patches.csv (label 0~16)
결과: MODELS/TAG/newcity/ 아래 summary.csv, {도시}_metrics.json, {도시}_prob.npy
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--new", required=True)
p.add_argument("--tta", action="store_true", help="8 방향 예측 평균")
p.add_argument("--outname", default="newcity", help="결과 하위 폴더 이름")
p.add_argument("--depth", type=int, default=17, help="점검용 얕은 모델일 때만 바꿈")
a = p.parse_args()

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from lcz_eval import lcz_metrics  # noqa: E402
from lcz_model import sen2lcz  # noqa: E402

model = sen2lcz(depth=a.depth, dim=16, drop_rate=0.2, fusion=True)
model.load_weights(os.path.join(a.model, "best.weights.h5"))
odir = os.path.join(a.model, a.outname); os.makedirs(odir, exist_ok=True)

rows, ys, ps = [], [], []
for f in sorted(glob.glob(os.path.join(a.new, "*_sen2.npy"))):
    city = os.path.basename(f)[:-len("_sen2.npy")]
    x = np.load(f)
    x = x.astype(np.float32) / 10000 if x.dtype == np.uint16 else x.astype(np.float32)  # uint16 = 원래 DN
    y = pd.read_csv(os.path.join(a.new, f"{city}_patches.csv"), encoding="utf-8-sig")["label"].to_numpy()
    if a.tta:
        prob = np.mean([model.predict(np.ascontiguousarray(np.rot90(x[:, :, ::-1] if f else x, k, axes=(1, 2))), batch_size=512, verbose=0)
                        for k in range(4) for f in (0, 1)], 0)
    else:
        prob = model.predict(x, batch_size=512, verbose=0)
    pred = prob.argmax(1)
    np.save(os.path.join(odir, f"{city}_prob.npy"), prob.astype(np.float32))
    m = lcz_metrics(y, pred)
    json.dump(m, open(os.path.join(odir, f"{city}_metrics.json"), "w"), indent=1)
    b = y < 10
    rows.append({"city": city, "n": len(y), "n_built": int(b.sum()),
                 "OA": m["OA"], "Kappa": m["Kappa"], "AA": m["AA"], "OA_b": m["OA_b"], "OA_nb": m["OA_nb"],
                 "OA_built_only": float((pred[b] == y[b]).mean()) if b.any() else np.nan})
    ys.append(y); ps.append(pred)
    print(rows[-1], flush=True)

m = lcz_metrics(np.concatenate(ys), np.concatenate(ps))
json.dump(m, open(os.path.join(odir, "ALL_metrics.json"), "w"), indent=1)
yc, pc = np.concatenate(ys), np.concatenate(ps); b = yc < 10
rows.append({"city": "ALL", "n": len(yc), "n_built": int(b.sum()), "OA": m["OA"], "Kappa": m["Kappa"],
             "AA": m["AA"], "OA_b": m["OA_b"], "OA_nb": m["OA_nb"], "OA_built_only": float((pc[b] == yc[b]).mean())})
t = os.path.join(a.model, "metrics_test.json")
if os.path.exists(t):
    s = json.load(open(t))
    rows.append({"city": "So2Sat_test", "n": int(sum(sum(r) for r in s["confusion_matrix"])),
                 **{k: s[k] for k in ["OA", "Kappa", "AA", "OA_b", "OA_nb"]}})
pd.DataFrame(rows).to_csv(os.path.join(odir, "summary.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
