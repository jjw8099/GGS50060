"""보고서용: 세 실험 모두 같은 지표(쌍 혼동률)로. 패널 = 3→7, 7→3, 6→9, 9→6 (실제 유형 중 짝 유형으로 예측된 비율).
줄 = So2Sat ReLU(기준), 새 도시 ReLU(실험 1, 기준 모델 1회), Clipped ReLU·Sigmoid(실험 2), ReLU+밤 지표 온도(실험 3).
점 = 3회 평균, 선 = 최소–최대, 회색 띠 = 기준 범위."""
import os, shutil, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F = '/mnt/c/정우/수업/26-2/[GGS.50060]기후와 지속가능성을 위한 인공지능 및 프로그래밍/Final/'
M = '/home/woo/GGS50060/neuron/models/'
ys = pd.read_csv(F + '드라이브_공유/GGS50060_LCZ/data/so2sat_test/testing_labels.csv').label.values
# 새 도시 17곳 (newcity_confusion_pairs.py 와 같은 묶음)
yn, pn = [], []
for fol, pdir in [('new_cities', F + 'original_code/models/base/newcity/'), ('new_cities_cand', M + 'base/newcity_cand_cpu/')]:
    for f in sorted(os.listdir(F + fol)):
        c = f[:-12]
        if f.endswith('_patches.csv') and os.path.exists(pdir + f'{c}_prob.npy') and c != 'Guilin':
            yn.append(pd.read_csv(F + fol + '/' + f, encoding='utf-8-sig').label.values); pn.append(np.load(pdir + f'{c}_prob.npy').argmax(1))
yn, pn = np.concatenate(yn), np.concatenate(pn)
PAIRS = [(2, 6), (6, 2), (5, 8), (8, 5)]  # 0-기준 번호: 2 = LCZ 3, 6 = LCZ 7, 5 = LCZ 6, 8 = LCZ 9
def rates(y, p): return [(p[y == a] == b).mean() for a, b in PAIRS]
ROWS = [('So2Sat test, ReLU (baseline)', 'base', [ys], [M + e for e in ['base', 'base_s1', 'base_s2']]),
        ('New cities, ReLU', 'exp1', None, None),
        ('Clipped ReLU', 'exp2', [ys], [M + e for e in ['clip1_s1', 'clip1_s2', 'clip1_s3']]),
        ('Sigmoid', 'exp2', [ys], [M + e for e in ['sigmoid', 'sigmoid_s1', 'sigmoid_s2']]),
        ('ReLU + night LST', 'exp3', [ys], [M + e for e in ['lst_s1', 'lst_s2', 'lst_s3']])]
V = []
for name, g, _, runs in ROWS:
    v = np.array([rates(yn, pn)]) if runs is None else np.array([rates(ys, np.load(r + '/prob_test.npy').argmax(1)) for r in runs])
    V.append(v); print(f'{name:32s}', ' '.join(f'{m:.2f}({lo:.2f}-{hi:.2f})' for m, lo, hi in zip(v.mean(0), v.min(0), v.max(0))))
COL = {'base': '#333333', 'exp1': '#2a5caa', 'exp2': '#8e5bb5', 'exp3': '#c0392b'}
GRP = {'exp1': 'Exp. 1', 'exp2': 'Exp. 2', 'exp3': 'Exp. 3'}
TIT = ['True LCZ 3 → predicted LCZ 7', 'True LCZ 7 → predicted LCZ 3', 'True LCZ 6 → predicted LCZ 9', 'True LCZ 9 → predicted LCZ 6']
plt.rcParams.update({'font.size': 17})
fig, ax = plt.subplots(2, 2, figsize=(19, 11), sharey=True)
y = np.arange(len(ROWS))[::-1]
for k, a in enumerate(ax.flat):
    b = V[0][:, k]; a.axvspan(b.min(), b.max(), color='0.88', zorder=0)
    for i, ((name, g, _, _), v) in enumerate(zip(ROWS, V)):
        x = v[:, k]; a.plot([x.min(), x.max()], [y[i]] * 2, color=COL[g], lw=3, solid_capstyle='round')
        a.plot(x.mean(), y[i], 'o', color=COL[g], ms=13, mec='white', mew=2)
    for yy in (y[0] - 0.5, y[1] - 0.5, y[3] - 0.5): a.axhline(yy, color='0.8', lw=1)
    a.set_xlim(0, 0.8); a.set_title(TIT[k], fontsize=19); a.grid(axis='x', alpha=0.3); a.set_axisbelow(True)
    a.spines[['top', 'right']].set_visible(False)
for a in ax[1]: a.set_xlabel('Share of true-class patches predicted as the pair class')
labs = [r[0] if r[1] == 'base' else f'{GRP[r[1]]}: {r[0]}' for r in ROWS]
for a in ax[:, 0]:
    a.set_yticks(y, labs)
    for t, r in zip(a.get_yticklabels(), ROWS): t.set_color(COL[r[1]])
fig.tight_layout()
out = '/home/woo/figs/lcz/report/pair_confusion_three_experiments.png'; os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110, bbox_inches='tight'); d = F + '그림/보고서/'; os.makedirs(d, exist_ok=True); shutil.copy(out, d); print(out)
