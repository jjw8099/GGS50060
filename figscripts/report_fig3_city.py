"""도시별 OA (위) + 라벨 조각의 건물형(LCZ 1–10) / 자연형(A–G) 비율 (아래). So2Sat 시험 도시, 새 도시 10곳, 건물 많은 새 도시."""
import numpy as np, pandas as pd, h5py, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, shutil
F = '/mnt/c/정우/수업/26-2/[GGS.50060]기후와 지속가능성을 위한 인공지능 및 프로그래밍/Final/'
so = {'Munich': .844, 'Sydney': .813, 'Guangzhou': .780, 'Moscow': .762, 'San Francisco': .758, 'Tehran': .659, 'Santiago': .658, 'Jakarta': .611, 'Mumbai': .577, 'Nairobi': .357}
new = {'Fuzhou': .97, 'Hefei': .96, 'Suzhou': .953, 'Guiyang': .95, 'Hangzhou': .947, 'Kunming': .94, 'Shenyang': .837, 'Zhengzhou': .678, 'Kolkata': .563, 'Marathonas': .444}
cand = {'Wenzhou': .916, 'Kathmandu': .824, 'Johannesburg': .684, 'Kochi': .579, 'Guayaquil': .52, 'Bhubaneswar': .353, 'Baghdad': .329}
y = pd.read_csv(F + '드라이브_공유/GGS50060_LCZ/data/so2sat_test/testing_labels.csv').label.values
C = h5py.File('geo/testing_geo.h5')['city'][:].astype(str)
share = {c: (y[C == c.lower().replace(' ', '')] <= 9).mean() for c in so}
for d, fol in [(new, 'new_cities'), (cand, 'new_cities_cand')]:
    for c in d: share[c] = (pd.read_csv(F + f'{fol}/{c}_patches.csv', encoding='utf-8-sig').label <= 9).mean()
groups = [('So2Sat test cities', so), ('New cities (LCZ Generator)', {**new, **cand})]
CB, CN = '#8c3b2e', '#7aa35b'
plt.rcParams.update({'font.size': 15})
fig, ax = plt.subplots(2, 2, figsize=(14, 8.2), sharey='row', gridspec_kw=dict(width_ratios=[len(g[1]) for g in groups], height_ratios=[1, 0.75], hspace=0.08, wspace=0.05))
for j, (t, d) in enumerate(groups):
    k = sorted(d, key=d.get, reverse=True); x = np.arange(len(k))
    a = ax[0, j]; a.bar(x, [d[c] for c in k], 0.7, color='#c0694f'); a.set_ylim(0, 1.08); a.set_title(t, fontsize=17, weight='bold')
    a.set_xticks(x, []); a.grid(axis='y', alpha=0.3); a.set_axisbelow(True)
    b = ax[1, j]; s = np.array([share[c] for c in k])
    b.bar(x, s, 0.7, color=CB, label='Built-up (LCZ 1–10)'); b.bar(x, 1 - s, 0.7, bottom=s, color=CN, label='Natural (LCZ A–G)')
    b.set_ylim(0, 1); b.set_xticks(x, k, rotation=40, ha='right')
    for q in (a, b): q.spines[['top', 'right']].set_visible(False)
    mo, ms = np.mean([d[c] for c in k]), s.mean()
    for i, c in enumerate(k): a.text(i, d[c] + 0.01, f'{d[c]:.2f}', ha='center', va='bottom', fontsize=10)
    print(t, 'city-mean OA', round(mo, 3), 'city-mean built share', round(ms, 3))
ax[0, 0].set_ylabel('Overall accuracy'); ax[1, 0].set_ylabel('Share of labeled patches')
h, l = ax[1, 1].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=16)
p = '/home/woo/figs/lcz/report/fig3_city_oa.png'; fig.savefig(p, dpi=250, bbox_inches='tight')
None; None
