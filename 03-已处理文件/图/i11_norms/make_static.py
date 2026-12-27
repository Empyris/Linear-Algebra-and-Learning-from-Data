# -*- coding: utf-8 -*-
"""
i11_norm_static.png —— §I.11 范数（书页 88–95）静态总图（两视角并排）

左：二维 p-范数单位球  |v1|^p + |v2|^p = 1 叠画 p=1, 2, ∞（+ p=0.5 参照其凹陷/不凸），
    标注顶点 (1,0),(0,1) 与对角线交点 x = 2^(-1/p) = 0.5 / 0.707 / 1。
右：S-范数单位球 2 v1^2 + 3 v2^2 ≤ 1 与单位圆 v1^2 + v2^2 ≤ 1，
    半轴 1/sqrt(2)=0.707 与 1/sqrt(3)=0.577 —— 较大系数 3 的 v2 轴反而短。

用法：python make_static.py [输出目录]   默认写到源码同目录
（本机 python 进程对 Desktop 所在盘无写权限，由 bash 拷回，见文件头说明）
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

plt.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

DEFAULT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR
os.makedirs(OUT_DIR, exist_ok=True)
OUT = os.path.join(OUT_DIR, 'i11_norm_static.png')

# ---------- Okabe-Ito 色盲友好调色 ----------
BLUE   = '#0072B2'
VERM   = '#D55E00'
GREEN  = '#009E73'
ORANGE = '#E69F00'
PURPLE = '#CC79A7'
GRAY   = '#7a7a7a'


# ---------- 数学 ----------
def ball_xy(p, n=4000):
    """|x|^p + |y|^p = 1 的极坐标参数化：r = (|cos|^p + |sin|^p)^(-1/p)"""
    th = np.linspace(0.0, 2.0 * np.pi, n)
    c, s = np.abs(np.cos(th)), np.abs(np.sin(th))
    r = (c ** p + s ** p) ** (-1.0 / p)
    return r * np.cos(th), r * np.sin(th)


def diag_cross(p):
    """y=x 与 |x|^p+|y|^p=1 在第一象限的交点：x = 2^(-1/p)"""
    return 2.0 ** (-1.0 / p)


def ell_xy(n=4000):
    """2 v1^2 + 3 v2^2 = 1"""
    th = np.linspace(0.0, 2.0 * np.pi, n)
    return np.cos(th) / np.sqrt(2.0), np.sin(th) / np.sqrt(3.0)


print('=== 对角交点 x = 2^(-1/p) ===')
for p in (1.0, 2.0, 0.5):
    print(f'  p={p:<4} x={diag_cross(p):.6f}')
print('=== S-norm 椭圆半轴 ===')
print(f'  v1 轴 = 1/sqrt(2) = {1/np.sqrt(2):.6f}')
print(f'  v2 轴 = 1/sqrt(3) = {1/np.sqrt(3):.6f}')
print(f'  点 (0.5,0.5): S = 2*.25+3*.25 = {2*0.25+3*0.25:.4f} > 1')


# ---------- 画布 ----------
W_IN, H_IN, DPI = 20.0, 8.0, 150          # -> 3000 x 1200 px，宽 >= 1600
fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
fig.patch.set_facecolor('white')

BW, BH = 0.295, 0.295 * W_IN / H_IN       # 0.7375；数据框物理尺寸为正方形
axL = fig.add_axes([0.030, 0.085, BW, BH])
axR = fig.add_axes([0.560, 0.085, BW, BH])
CENTER = 0.430

fig.text(CENTER, 0.945, '换尺子就换形状：$p$-范数单位球 与 $S$-范数单位球',
         fontsize=30, ha='center', va='center', weight='bold', color='#111111')
fig.add_artist(Line2D([CENTER, CENTER], [0.060, 0.890], transform=fig.transFigure,
                      color='#cfcfcf', lw=2.0, zorder=0))

BOX = dict(boxstyle='round,pad=0.22', fc='white', ec='none', alpha=0.88)


def setup(ax):
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.55, 1.55)
    ax.set_aspect('equal')
    ax.set_xlabel('$v_1$', fontsize=16)
    ax.set_ylabel('$v_2$', fontsize=16)
    ax.tick_params(labelsize=13)
    ax.axhline(0, color='#cccccc', lw=0.8, zorder=0)
    ax.axvline(0, color='#cccccc', lw=0.8, zorder=0)


# ================= 左面板：p-范数单位球 =================
setup(axL)

# p=∞ 正方形 [−1,1]^2（虚线）
axL.plot([1, 1, -1, -1, 1], [1, -1, -1, 1, 1], color=GREEN, lw=2.2,
         ls=(0, (6, 3)), zorder=3)
# p=2 单位圆
th = np.linspace(0, 2 * np.pi, 720)
axL.plot(np.cos(th), np.sin(th), color=BLUE, lw=2.4, zorder=3)
# p=1 菱形（实线 + 主角）
axL.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color=VERM, lw=3.0, zorder=4)
# p=0.5 凹陷（点划线），并在第一象限给凹陷区加斜线
Xp, Yp = ball_xy(0.5)
axL.plot(Xp, Yp, color=PURPLE, lw=2.2, ls=(0, (4, 2, 1, 2)), zorder=4)
xq = np.linspace(0.0, 1.0, 800)
yq = (1.0 - xq ** 0.5) ** 2
axL.fill_between(xq, yq, 1.0 - xq, facecolor=PURPLE, alpha=0.14,
                 hatch='///', edgecolor=PURPLE, lw=0.0, zorder=2)

# 贴身曲线标签
axL.text(0.42, 0.44, r'$p=1$', color=VERM, fontsize=17, ha='center', va='center',
         weight='bold', zorder=8, bbox=BOX)
axL.text(-0.86, 0.64, r'$p=2$', color=BLUE, fontsize=17, ha='center', va='center',
         weight='bold', zorder=8, bbox=BOX)
axL.text(0.92, -0.52, r'$p=\infty$', color=GREEN, fontsize=17, ha='center', va='center',
         weight='bold', zorder=8, bbox=BOX)
axL.text(0.86, 0.60, r'$p=0.5$', color=PURPLE, fontsize=15, ha='left', va='center',
         zorder=8, bbox=BOX)
axL.annotate('凹陷（$p<1$ 不凸）', xy=(0.45, 0.31), xytext=(1.16, 0.86),
             fontsize=13, color=PURPLE, ha='left', va='center',
             arrowprops=dict(arrowstyle='-|>', color=PURPLE, lw=1.5,
                             shrinkA=2, shrinkB=2, connectionstyle='arc3,rad=0.18'),
             zorder=9)

# 四个顶点 + 贴边坐标
for x, y, dx, dy, ha, va in [(1, 0, 0.07, -0.10, 'left', 'top'),
                             (-1, 0, -0.07, -0.10, 'right', 'top'),
                             (0, 1, -0.09, 0.08, 'right', 'bottom'),
                             (0, -1, 0.08, -0.10, 'left', 'top')]:
    axL.plot([x], [y], 'o', ms=10, color='black', zorder=7)
    axL.text(x + dx, y + dy, f'({x},{y})', fontsize=14, ha=ha, va=va,
             color='black', zorder=8, bbox=BOX)

# 对角线 y=x：三个交点 x = 2^(-1/p) = 0.5, 0.707, 1
xs = np.linspace(-1.45, 1.45, 2)
axL.plot(xs, xs, color='#b4b4b4', lw=1.1, ls=(0, (1, 3)), zorder=1)
for p, col in [(0.5, PURPLE), (1, VERM), (2, BLUE)]:
    xd = diag_cross(p)
    axL.plot([xd], [xd], 'o', ms=7, color=col, mfc='white', mew=2.0, zorder=7)
axL.plot([1], [1], 'o', ms=8, color=GREEN, zorder=7)
axL.text(-1.45, -1.45, '对角交点 $x=2^{-1/p}$：$0.5$ / $0.707$ / $1$',
         fontsize=13, ha='left', va='bottom', color='#222222', zorder=9, bbox=BOX)

axL.set_title('$p=1$ 的顶点落在坐标轴上 $(1,0),(0,1)$；$p=\\infty$ 是方形 $[-1,1]^2$',
              fontsize=17, pad=14, color='#111111')

# ================= 右面板：S-范数球 vs 单位圆 =================
setup(axR)

# 单位圆 r=1（虚线）
axR.plot(np.cos(th), np.sin(th), color=BLUE, lw=2.4, ls=(0, (6, 3)), zorder=3)
# S-norm 椭圆 2 v1^2 + 3 v2^2 = 1（实线）
ex, ey = ell_xy()
axR.plot(ex, ey, color=VERM, lw=3.0, zorder=4)

# 半轴端点 + 数值
a1, a2 = 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(3.0)
axR.plot([a1], [0], 'o', ms=10, color='black', zorder=7)
axR.plot([0], [a2], 'o', ms=10, color='black', zorder=7)
axR.plot([1], [0], 'o', ms=8, color=BLUE, mfc='white', mew=2.0, zorder=7)
axR.plot([0], [1], 'o', ms=8, color=BLUE, mfc='white', mew=2.0, zorder=7)

# 半轴：从原点到椭圆端点的橙色粗线段 + 贴线段的数值（不压任何曲线）
axR.plot([0, a1], [0, 0], color=VERM, lw=4.5, solid_capstyle='butt', zorder=5)
axR.plot([0, 0], [0, a2], color=VERM, lw=4.5, solid_capstyle='butt', zorder=5)
axR.text(a1 / 2.0, 0.06, '$0.707$', fontsize=16, ha='center', va='bottom',
         color=VERM, weight='bold', zorder=9)
axR.text(-0.05, a2 / 2.0, '$0.577$', fontsize=16, ha='right', va='center',
         color=VERM, weight='bold', zorder=9)
axR.text(1.04, 0.56, '$r=1$', fontsize=14, ha='left', va='center',
         color=BLUE, zorder=8, bbox=BOX)

# 贴身曲线标签（都放在圆外的空白区，不压线）
axR.text(-1.46, 0.90, '单位圆', fontsize=14, ha='left', va='center',
         color=BLUE, zorder=8, bbox=BOX)
axR.text(-1.46, -0.40, '$S=1$', fontsize=17, ha='left', va='center',
         color=VERM, weight='bold', zorder=8, bbox=BOX)

# 主张句（可反驳）：较大系数的轴反而短
axR.text(-1.46, 1.42, '$v_2$ 的系数 3 更大，半轴反而短：\n$0.577<0.707$', fontsize=14,
         ha='left', va='top', color=VERM, weight='bold', zorder=10, bbox=BOX)

axR.set_title('$S$ 范数单位球 与 单位圆：$2v_1^2+3v_2^2\\leq 1$',
              fontsize=17, pad=14, color='#111111')

fig.savefig(OUT, bbox_inches='tight', facecolor='white', pad_inches=0.12)
im = Image.open(OUT)
print('saved', OUT, im.size, os.path.getsize(OUT), 'bytes')
