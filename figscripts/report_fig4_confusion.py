"""새 도시 17곳(base 시드 0) 대 So2Sat 시험 도시: (1) 건물형 1–10 행 정규화 혼동 행렬 나란히, 열 'Natural' = 자연형으로 답함.
(2) 실제 LCZ 3, 7, 6, 9 조각이 어디로 가나: 맞힘 / 짝 유형(3↔7, 6↔9) / 그 밖, 도시별(그 유형 15장 이상) 누적 막대."""
import os, shutil, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F = '/mnt/c/정우/수업/26-2/[GGS.50060]기후와 지속가능성을 위한 인공지능 및 프로그래밍/Final/'
L = "1 2 3 4 5 6 7 8 9 10 A B C D E F G".split()
ys = pd.read_csv(F + '드라이브_공유/GGS50060_LCZ/data/so2sat_test/testing_labels.csv').label.values; ps = np.load('neuron/models/base/prob_test.npy').argmax(1)
city = {}
for fol, pdir in [('new_cities', F + 'original_code/models/base/newcity/'), ('new_cities_cand', 'neuron/models/base/newcity_cand_cpu/')]:
    for f in sorted(os.listdir(F + fol)):
        c = f[:-12]
        if f.endswith('_patches.csv') and os.path.exists(pdir + f'{c}_prob.npy') and c != 'Guilin':
            city[c] = (pd.read_csv(F + fol + '/' + f, encoding='utf-8-sig').label.values, np.load(pdir + f'{c}_prob.npy').argmax(1))
yn = np.concatenate([v[0] for v in city.values()]); pn = np.concatenate([v[1] for v in city.values()])
def cm(y, p):
    M = np.zeros((10, 11)); 
    for t in range(10):
        m = y == t
        if m.sum(): M[t, :10] = [(p[m] == k).mean() for k in range(10)]; M[t, 10] = (p[m] > 9).mean()
    return M, np.array([(y == t).sum() for t in range(10)])
plt.rcParams.update({'font.size': 14})
fig, ax = plt.subplots(1, 2, figsize=(15, 7.6))
for a, (y, p, t) in zip(ax, [(ys, ps, 'So2Sat test cities'), (yn, pn, 'New cities (17, LCZ Generator labels)')]):
    M, n = cm(y, p); a.imshow(M, cmap='Blues', vmin=0, vmax=1)
    for i in range(10):
        for k in range(11):
            if n[i] and M[i, k] >= 0.005: a.text(k, i, f'{M[i, k] * 100:.0f}', ha='center', va='center', fontsize=13, color='white' if M[i, k] > 0.5 else 'black')
    a.set_xticks(range(11), [f'LCZ {l}' for l in L[:10]] + ['Natural'], rotation=50, ha='right', fontsize=13); a.set_yticks(range(10), [f'LCZ {L[i]} ({n[i]})' for i in range(10)], fontsize=13)
    a.axvline(9.5, color='k', lw=1.2); a.set_xlabel('Predicted label'); a.set_ylabel('True label (patches)'); a.set_title(t + ',\nrow-normalized (%)', fontsize=15)
    for (r, c) in [(2, 6), (6, 2), (5, 8), (8, 5)]: a.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fill=False, ec='#e31a1c', lw=3))
fig.tight_layout(); p1 = '/home/woo/figs/lcz/report/fig4_confusion.png'; fig.savefig(p1, dpi=250, bbox_inches='tight')
# (2)
