"""학습된 ReLU, sigmoid 모델에서 합성곱 층마다 (추론 상태, 시험 패치 512장):
- act_slope : 활성화 미분 f'(u) 평균 (역전파 때 기울기에 곱해지는 값; sigmoid 최대 0.25, ReLU = 켜진 비율)
- bn_gain   : BatchNorm 이 곱하는 배율 |gamma| / sqrt(이동 분산 + eps) 의 채널 평균
- act_std   : 활성화 출력의 표준편차 (다음 합성곱 입력의 퍼짐)
결과 bn_measure.csv"""
import numpy as np, pandas as pd, keras
from keras import layers
from lcz_model import sen2lcz
x = np.load("test512.npy").astype(np.float32) / 10000
rows = []
for act, wf in [("relu", "trk_relu.weights.h5"), ("sigmoid", "trk_sigmoid.weights.h5")]:
    m = sen2lcz(input_shape=(32, 32, 10), depth=17, dim=16, drop_rate=0.2, fusion=True, act=act)
    m.load_weights(wf)
    bns = [l for l in m.layers if isinstance(l, layers.BatchNormalization)]
    acts = [l for l in m.layers if isinstance(l, layers.Activation)]
    assert len(bns) == 16 and len(acts) == 16
    sub = keras.Model(m.input, [b.input for b in bns] + [a.output for a in acts])
    out = sub.predict(x, batch_size=128, verbose=0); Z, A = out[:16], out[16:]
    for k, (b, z, a) in enumerate(zip(bns, Z, A)):
        g, beta, mu, var = [np.asarray(w) for w in b.get_weights()]
        sc = g / np.sqrt(var + b.epsilon); u = sc * (z - mu) + beta
        d = (1 / (1 + np.exp(-u))) * (1 - 1 / (1 + np.exp(-u))) if act == "sigmoid" else (u > 0).astype(np.float32)
        rows.append(dict(act=act, layer=k + 1, act_slope=float(d.mean()), bn_gain=float(np.abs(sc).mean()),
                         act_std=float(a.std(axis=(0, 1, 2)).mean()), conv_std=float(z.std(axis=(0, 1, 2)).mean())))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("bn_measure.csv", index=False); print("DONE")
