"""clipped ReLU (상한 1) 모델 clip1_s1 에서 합성곱 층마다 (추론 상태, 시험 패치 512장), bn_measure.py 와 같은 방식:
act_slope = f'(u) 평균 = 0<u<1 인 비율, frac_cap = u>=1 (상한에 걸림), frac_off = u<=0 (꺼짐). 결과 bn_measure_clip.csv"""
import numpy as np, pandas as pd, keras
from keras import layers
from lcz_model_clip import sen2lcz
x = np.load("test512.npy").astype(np.float32) / 10000
m = sen2lcz(input_shape=(32, 32, 10), depth=17, dim=16, drop_rate=0.2, fusion=True, act="relu1")
m.load_weights("clip1_s1.weights.h5")
bns = [l for l in m.layers if isinstance(l, layers.BatchNormalization)]
acts = [l for l in m.layers if isinstance(l, layers.ReLU)]
assert len(bns) == 16 and len(acts) == 16
out = keras.Model(m.input, [b.input for b in bns] + [a.output for a in acts]).predict(x, batch_size=128, verbose=0)
rows = []
for k, (b, z, a) in enumerate(zip(bns, out[:16], out[16:])):
    g, beta, mu, var = [np.asarray(w) for w in b.get_weights()]
    sc = g / np.sqrt(var + b.epsilon); u = sc * (z - mu) + beta
    rows.append(dict(act="relu1", layer=k + 1, act_slope=float(((u > 0) & (u < 1)).mean()), frac_cap=float((u >= 1).mean()),
                     frac_off=float((u <= 0).mean()), bn_gain=float(np.abs(sc).mean()), act_std=float(a.std(axis=(0, 1, 2)).mean())))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("bn_measure_clip.csv", index=False); print("DONE")
