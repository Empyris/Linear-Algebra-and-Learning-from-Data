# -*- coding: utf-8 -*-
"""
i11_norm_dual.gif —— §I.11 范数联动动图（单画布双面板，共享一个 render(t)）

横轴参数 p 从 0.5 线性升到 4.0（57 帧，t=i/56；i=8 恰为 p=1 临界帧）。

左面板：|x|^p + |y|^p = 1 单位球随 p 变形（灰色虚线菱形 = p=1 参照）。
        p<1 用红橙色并给凹陷加斜线填充（标"不凸 · 三角不等式失效"）；
        p>=1 用蓝色（凸）。标对角线交点 x = 2^(-1/p) 的数值随 p 走。
右面板：三角不等式残差 R(p) = ||v+w||_p - ||v||_p - ||w||_p = 2^(1/p) - 2
        （v=(1,0), w=(0,1)），在 p=1 处过零：p<1 时 R>0（失效）；p>1 时 R<0（严格）。
两面板共享同一个 p（同色虚线竖标 + 同一数值）。

用法：python make_anim.py [输出目录]
  → <输出目录>/frames/f000.png ... f056.png
  → <输出目录>/i11_norm_dual.gif
  → <输出目录>/i11_norm_gif_frame0.png, i11_norm_gif_frame56.png（从 gif 提取的首/末帧）
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

DEFAULT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR
FRAMES = os.path.join(OUT_DIR, 'frames')
os.makedirs(FRAMES, exist_ok=True)

P_START, P_END = 0.5, 4.0
NFRAME = 57                       # i=8 -> t=8/56=1/7 -> p=1 正好是临界帧
DURATION_MS = 90

BLUE   = '#0072B2'               # p >= 1（凸）
VERM   = '#D55E00'               # p < 1（不凸，失效）
GREEN  = '#009E73'
PURPLE = '#CC79A7'
MARK   = '#222222'               # 两面板共用的"当前 p"标记色
BOX = dict(boxstyle='round,pad=0.28', fc='white', ec='#dddddd', alpha=0.93)


def ball_xy(p, n=3000):
    """|x|^p + |y|^p = 1 的极坐标参数化"""
    th = np.linspace(0.0, 2.0 * np.pi, n)
    c, s = np.abs(np.cos(th)), np.abs(np.sin(th))
    r = (c ** p + s ** p) ** (-1.0 / p)
    return r * np.cos(th), r * np.sin(th)


def R(p):
    """R(p) = 2^(1/p) - 2,  v=(1,0), w=(0,1)"""
    return 2.0 ** (1.0 / p) - 2.0


print('=== 关键帧 R(p) ===')
for p in (0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
    print(f'  p={p:<4} R={R(p):+.4f}  对角交点 2^(-1/p)={2.0**(-1.0/p):.4f}')

fig = plt.figure(figsize=(16, 8), dpi=100)      # -> 1600 x 800 px
fig.patch.set_facecolor('white')
axL = fig.add_axes([0.045, 0.12, 0.32, 0.64])    # 正方形：0.32*16 = 0.64*8 = 5.12 in
axR = fig.add_axes([0.50, 0.12, 0.47, 0.64])

pv = np.linspace(P_START, P_END, 900)
Rv = R(pv)


def render(t, path):
    p = P_START + (P_END - P_START) * t
    hot = p < 1.0

    # ---------------- 左：ℓp 单位球 ----------------
    axL.cla()
    axL.set_xlim(-1.55, 1.55)
    axL.set_ylim(-1.55, 1.55)
    axL.set_aspect('equal')
    axL.set_xlabel('$x$', fontsize=15)
    axL.set_ylabel('$y$', fontsize=15)
    axL.tick_params(labelsize=12)
    axL.axhline(0, color='#dddddd', lw=0.8, zorder=0)
    axL.axvline(0, color='#dddddd', lw=0.8, zorder=0)

    # p=1 参照：灰色虚线菱形 + y=x 对角线
    axL.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color='#9a9a9a', lw=1.8,
             ls=(0, (5, 3)), zorder=2)
    axL.plot([-1.45, 1.45], [-1.45, 1.45], color='#c4c4c4', lw=1.0,
             ls=(0, (1, 3)), zorder=1)
    axL.text(0.80, -0.34, r'$p=1$ 参照', color='#7a7a7a', fontsize=12, ha='center',
             va='center', zorder=6, bbox=dict(boxstyle='round,pad=0.15', fc='white',
                                              ec='none', alpha=0.78))

    X, Y = ball_xy(p)
    col = VERM if hot else BLUE
    axL.plot(X, Y, color=col, lw=3.2, zorder=4)

    # p<1：凹陷（第一象限里 p=1 菱形与曲线之间缺掉的那块）
    if hot:
        xq = np.linspace(0.0, 1.0, 600)
        yq = (1.0 - xq ** p) ** (1.0 / p)
        axL.fill_between(xq, yq, 1.0 - xq, where=(yq <= 1.0 - xq),
                         facecolor=VERM, alpha=0.16, hatch='///',
                         edgecolor=VERM, lw=0, zorder=1)

    # 对角交点 x = 2^(-1/p)（动态数值）
    xd = 2.0 ** (-1.0 / p)
    axL.plot([xd], [xd], 'o', ms=9, color=MARK, zorder=8)
    axL.text(0.05, 1.40, f'对角交点 $x=2^{{-1/p}}$ = {xd:.3f}', color=MARK, fontsize=13,
             ha='left', va='center', zorder=9, bbox=BOX)

    axL.text(0.03, 0.965, f'p = {p:.2f}', transform=axL.transAxes, fontsize=19,
             weight='bold', color=(VERM if hot else '#1b1b1b'), ha='left', va='top',
             bbox=BOX, zorder=10)
    axL.set_title(r'$\ell_p$ 单位球' + (r'：$p<1$ 不凸，三角不等式失效' if hot
                                       else r'：$p\geq 1$ 凸，三角不等式成立'),
                  fontsize=14, pad=10, color=(VERM if hot else '#1b1b1b'))

    # ---------------- 右：R(p) ----------------
    axR.cla()
    axR.set_xlim(0.35, 4.25)
    axR.set_ylim(-1.05, 2.40)
    axR.set_xlabel('$p$', fontsize=15)
    axR.set_ylabel(r'$R(p)$', fontsize=15)
    axR.tick_params(labelsize=12)
    axR.grid(alpha=0.18, lw=0.7)

    # p<1 失效区
    axR.axvspan(P_START, 1.0, facecolor=VERM, alpha=0.14, lw=0, zorder=0)
    axR.axhline(0.0, color='#7a7a7a', lw=1.2, zorder=1)
    axR.axvline(1.0, color='#7a7a7a', lw=1.2, ls=(0, (4, 3)), zorder=1)
    axR.plot(pv, Rv, color='#333333', lw=2.2, zorder=3)
    axR.plot([1.0], [0.0], 'o', ms=8, color='#333333', mfc='white', mew=1.8, zorder=5)
    axR.text(1.07, 0.08, r'$R(1)=0$（临界）', fontsize=13, color='#333333',
             ha='left', va='bottom', zorder=6)

    axR.text(1.10, 1.55, 'p<1：$R>0$，三角不等式失效', fontsize=13,
             color=VERM, ha='left', va='center', zorder=6, bbox=BOX)
    axR.annotate('', xy=(0.80, 0.95), xytext=(1.08, 1.42),
                 arrowprops=dict(arrowstyle='-|>', color=VERM, lw=1.6,
                                 shrinkA=2, shrinkB=2, connectionstyle='arc3,rad=0.15'),
                 zorder=6)
    axR.text(1.85, -0.93, 'p>1：$R<0$，严格三角不等式', fontsize=13,
             color='#1b1b1b', ha='left', va='center', zorder=6, bbox=BOX)

    # 当前 p（与左面板同色、同一条 p 语义）
    axR.axvline(p, color=MARK, lw=1.8, ls=(0, (4, 3)), alpha=0.9, zorder=4)
    axR.plot([p], [R(p)], 'o', ms=10, color=MARK, zorder=8)
    axR.text(0.975, 0.955, f'R = {R(p):+.4f}', transform=axR.transAxes, fontsize=17,
             weight='bold', color=(VERM if hot else '#1b1b1b'), ha='right', va='top',
             bbox=BOX, zorder=10)
    axR.set_title(r'三角不等式残差 $R(p)=2^{1/p}-2$（$v=(1,0),\,w=(0,1)$）',
                  fontsize=14, pad=10, color='#1b1b1b')

    fig.suptitle('同一个 $p$：单位球形状 与 三角不等式残差', fontsize=18, y=0.975)
    fig.savefig(path, facecolor='white')
    return p, R(p), hot, xd


if __name__ == '__main__':
    for i in range(NFRAME):
        t = i / (NFRAME - 1)
        p, rv, hot, xd = render(t, os.path.join(FRAMES, f'f{i:03d}.png'))
        if i in (0, 8, NFRAME - 1):
            print(f'frame {i:03d}: p={p:.3f} R={rv:+.4f} hot={hot} xd={xd:.4f}')
    print('frames ->', FRAMES, NFRAME, '张')

    # ---- Pillow 合成 gif ----
    imgs = [Image.open(os.path.join(FRAMES, f'f{i:03d}.png')).convert('RGB')
            for i in range(NFRAME)]
    GIF = os.path.join(OUT_DIR, 'i11_norm_dual.gif')
    imgs[0].save(GIF, save_all=True, append_images=imgs[1:], duration=DURATION_MS,
                 loop=0, optimize=False)
    print('saved', GIF, os.path.getsize(GIF), 'bytes')

    # ---- 从最终 gif 提取首帧 / 末帧 png 供 read_image 复核 ----
    g = Image.open(GIF)
    print('gif size', g.size, 'n_frames', g.n_frames)
    g.seek(0)
    g.convert('RGB').save(os.path.join(OUT_DIR, 'i11_norm_gif_frame0.png'))
    g.seek(g.n_frames - 1)
    g.convert('RGB').save(os.path.join(OUT_DIR, 'i11_norm_gif_frame_last.png'))
    print('gif frames png ->', OUT_DIR)
