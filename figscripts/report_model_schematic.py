"""보고서 그림 2: Sen2LCZ-Net-MF 구조도 (AGU 포스터 F_model_schematic 모양: 입체 상자, 노란 점선 흐름, 아래 두 줄 표).
논문 그림 2 의 h, w, f 대신 확정된 숫자(입력 32x32x10, 첫 블록 필터 16)를 적음."""
import os, shutil, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch

plt.rcParams.update({'font.size': 17, 'font.family': 'DejaVu Sans'})
GREY, GREEN, YEL, BLUE = '#b5b5b5', '#a8cf6f', '#ffe08a', '#7fa7d6'

def darker(c, f):
    c = np.array(matplotlib.colors.to_rgb(c)); return tuple(c * f)

def slab(ax, x, y, thick, size, color, z=3, img=None):
    """두께(thick) x 높이(size) 앞면 + 오른쪽 위로 비스듬한 옆면(공간 크기). (x, y) = 앞면 가운데 아래."""
    dx, dy = size * 0.55, size * 0.35
    x0, y0 = x - thick / 2, y - size / 2
    ax.add_patch(Polygon([(x0 + thick, y0), (x0 + thick + dx, y0 + dy), (x0 + thick + dx, y0 + size + dy), (x0 + thick, y0 + size)],
                         closed=True, fc=darker(color, 0.8), ec='0.35', lw=1, zorder=z))
    ax.add_patch(Polygon([(x0, y0 + size), (x0 + dx, y0 + size + dy), (x0 + thick + dx, y0 + size + dy), (x0 + thick, y0 + size)],
                         closed=True, fc=darker(color, 1.0), ec='0.35', lw=1, zorder=z))
    ax.add_patch(Rectangle((x0, y0), thick, size, fc=darker(color, 0.92), ec='0.35', lw=1, zorder=z))
    return (x0 + thick + dx / 2, y0 + size + dy / 2)            # 옆면 위쪽 가운데 (출력 화살표 출발점)

def image_slab(ax, x, y, size, rgb, z=3):
    """입력: 옆면(비스듬한 평행사변형)에 실제 patch 화소를 하나씩 다각형으로 그림."""
    from matplotlib.collections import PolyCollection
    dx, dy = size * 0.55, size * 0.35; thick = 0.12
    x0, y0 = x - thick / 2, y - size / 2; n = rgb.shape[0]
    polys, cols = [], []
    for r in range(n):
        for c in range(n):
            u0, u1 = c / n, (c + 1) / n; v0, v1 = 1 - (r + 1) / n, 1 - r / n
            P = [(x0 + thick + u * dx, y0 + u * dy + v * size) for u, v in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]]
            polys.append(P); cols.append(rgb[r, c])
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.4, zorder=z))
    ax.add_patch(Polygon([(x0 + thick, y0), (x0 + thick + dx, y0 + dy), (x0 + thick + dx, y0 + size + dy), (x0 + thick, y0 + size)],
                         closed=True, fc='none', ec='0.35', lw=1, zorder=z + 1))
    ax.add_patch(Rectangle((x0, y0), thick, size, fc='0.55', ec='0.35', lw=1, zorder=z + 1))
    ax.add_patch(Polygon([(x0, y0 + size), (x0 + dx, y0 + size + dy), (x0 + thick + dx, y0 + size + dy), (x0 + thick, y0 + size)],
                         closed=True, fc='0.7', ec='0.35', lw=1, zorder=z + 1))

def bar(ax, x, y, length, color, z=3):
    """GAP, dense 출력: 가는 막대(1x1xC)."""
    slab(ax, x, y, 0.10, length * 0.0 + 0.10, color, z)  # placeholder (not used)

# ---- 입력 영상 (Nairobi patch, 실제 색)
P = '/home/woo/GGS50060/so2sat_rgb_tmp/nairobi_patch19694_10b.npy'
x10 = np.load(P).astype(np.float32); x10 = x10 / 10000 if x10.max() > 2 else x10
rgb = x10[..., [2, 1, 0]]; lo, hi = np.percentile(rgb, [2, 98]); rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)

fig, ax = plt.subplots(figsize=(15, 7.2))
ax.set_xlim(-0.2, 16.0); ax.set_ylim(-4.25, 3.6); ax.axis('off')
XC = [0.9, 2.95, 5.0, 6.85, 8.55, 10.45, 12.35, 14.4]          # 열 가운데
SEP = [(a + b) / 2 for a, b in zip(XC[:-1], XC[1:])]
Y0 = 0.0                                                        # 노란 점선 흐름 높이
ax.plot([0.2, 15.6], [Y0, Y0], ls=(0, (6, 4)), color='#d9a520', lw=3, zorder=1)
ax.annotate('', xy=(15.9, Y0), xytext=(15.5, Y0), arrowprops=dict(arrowstyle='-|>', color='#d9a520', lw=3, mutation_scale=25), zorder=1)

# 입력
image_slab(ax, XC[0] - 0.55, Y0, 2.4, rgb)
# 블록: (공간 크기, conv 채널, pool 채널) -> 상자 높이와 두께
SZ = {32: 2.4, 16: 1.55, 8: 1.0, 4: 0.62}
TH = {16: 0.14, 32: 0.22, 64: 0.34, 128: 0.5}
blocks = [(32, 16, 32), (16, 32, 64), (8, 64, 128), (4, 128, None)]
heads_y = [2.55, 1.85, 1.15, Y0]
taps = []
for b, (s, c, cp) in enumerate(blocks):
    xc = XC[b + 1]
    if cp is None:
        top = slab(ax, xc - 0.35, Y0, TH[c], SZ[s], GREY); taps.append((xc - 0.35 + TH[c] / 2 + SZ[s] * 0.55, Y0, True))
    else:
        slab(ax, xc - 0.62, Y0, TH[c], SZ[s], GREY)
        top = slab(ax, xc + 0.42, Y0, TH[cp], SZ[s // 2], GREEN); taps.append((top[0], top[1], False))

# GAP 막대, dense, 평균
GX, DX, AX = XC[5], XC[6], XC[7]
for b, ((tx, ty, on_line), yh) in enumerate(zip(taps, heads_y)):
    if not on_line:
        ax.plot([tx, tx, GX - 0.75], [ty, yh, yh], ls=(0, (4, 3)), color=BLUE, lw=2, zorder=2)
        ax.annotate('', xy=(GX - 0.62, yh), xytext=(GX - 0.8, yh), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=2, mutation_scale=18), zorder=2)
    L = 0.55 + 0.25 * b                                          # 채널 수에 따라 길이
    ax.add_patch(Polygon([(GX - 0.6, yh - 0.12), (GX - 0.6 + L, yh - 0.12 + L * 0.35), (GX - 0.6 + L, yh + 0.12 + L * 0.35), (GX - 0.6, yh + 0.12)],
                         closed=True, fc=GREEN, ec='0.35', lw=1, zorder=3))
    ax.add_patch(Polygon([(DX - 0.35, yh - 0.12), (DX - 0.05, yh - 0.12 + 0.105), (DX - 0.05, yh + 0.12 + 0.105), (DX - 0.35, yh + 0.12)],
                         closed=True, fc=YEL, ec='0.35', lw=1, zorder=3))
    ax.plot([GX - 0.6 + L + 0.05, DX - 0.4], [yh + 0.1, yh], color='0.5', lw=1.2, zorder=2)
    ax.plot([DX - 0.02, AX - 0.45], [yh + 0.05, 1.3], color='0.5', lw=1.2, zorder=2)
slab(ax, AX - 0.25, 1.3, 0.45, 0.9, YEL)
ax.text(AX - 0.08, 1.3, 'LCZ', ha='center', va='center', fontsize=15, weight='bold', zorder=6)

# 아래 표
NAMES = ['Input\n(Sentinel-2)', 'Block 1', 'Block 2', 'Block 3', 'Block 4', 'Global\naverage\npooling', 'Dense +\nsoftmax', 'Average\n(MF)']
SUB = [''] * 8
DIMS = ['32×32×10', '32×32×16\n→ 16×16×32', '16×16×32\n→ 8×8×64', '8×8×64\n→ 4×4×128', '4×4×128', '1×1×32, 64,\n128, 128', '4 × (1×17)', '1×17']
YT, YL, YD = -1.75, -3.1, -3.7
for i, (x, n, s, d) in enumerate(zip(XC, NAMES, SUB, DIMS)):
    ax.text(x, YT, n, ha='center', va='top', fontsize=17, weight='bold' if 1 <= i <= 4 else 'normal')
    if s: ax.text(x, YT - 0.45, s, ha='center', va='top', fontsize=14, linespacing=1.15)
    ax.text(x, YD, d, ha='center', va='center', fontsize=14)
ax.plot([0.0, 15.8], [YL + 0.05, YL + 0.05], color='0.55', lw=1.2)
ax.text((SEP[0] + SEP[4]) / 2, YT - 0.62, 'each block: [Conv 3×3 → BN → ReLU] × 4,\nthen max + average pooling (none after Block 4)',
        ha='center', va='top', fontsize=14, linespacing=1.2, bbox=dict(fc='white', ec='none', pad=1), zorder=5)
for i_, s_ in enumerate(SEP):
    ax.plot([s_, s_], [-1.55, -2.15] if 1 <= i_ <= 3 else [-1.55, YL + 0.05], color='0.3', lw=1)
    ax.plot([s_, s_], [YL + 0.05, -4.2], color='0.3', lw=1)

out = '/home/woo/figs/lcz/report/fig2_model_schematic.png'
fig.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
d = '/mnt/c/정우/수업/26-2/[GGS.50060]기후와 지속가능성을 위한 인공지능 및 프로그래밍/Final/그림/보고서/'; os.makedirs(d, exist_ok=True); shutil.copy(out, d); print(out)
