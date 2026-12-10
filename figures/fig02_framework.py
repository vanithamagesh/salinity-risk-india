import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle
from figstyle import *
figstyle.WANT = "Fig02_framework.png"
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5})

Wd, Ht = 700, 548
fig = plt.figure(figsize=(Wd/100, Ht/100)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wd); ax.set_ylim(0, Ht); ax.axis("off")
FS = 8.5
def block(x, y, w, h, s, fc="white", fs=FS):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="black", lw=0.7, zorder=3)); ax.text(x+w/2, y+h/2-0.5, s, fontsize=fs, ha="center", va="center", linespacing=1.18, zorder=4)
def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7.5, lw=0.8, color="black", shrinkA=0, shrinkB=0, zorder=5))
def line(pts): ax.plot(*zip(*pts), color="black", lw=0.8, zorder=2, solid_joinstyle="miter")
def stage(ytop, h, title, tint, edge):
    ax.add_patch(Rectangle((8, ytop-h), 684, h, fc="white", ec="#6E6E6E", lw=0.7, ls=(0, (4, 2)), zorder=1))
    t = ax.text(20, ytop-12, title, fontsize=9, ha="left", va="center", zorder=4, fontweight="regular")
tints = [("#EEF4FB", "#2F6DB5"), ("#EEF7F0", "#2E8B57"), ("#FDF5E6", "#C77B14"), ("#FBEEF0", "#B23A48")]
keyf = ["#DCE6F0"]*4

S1 = 540; stage(S1, 104, "Stage 1. Data assembly", *tints[0]); by, bh = S1-92, 58; xs = [22, 190, 358, 526]; bw = 152
t1 = ["CGWB annual tabulations\n2019–2024\n75,711 rows", "Screening of coordinates,\npH, EC, duplicates\nand location", "Cleaned dataset\n71,555 records\n33,455 wells", "Binary label\n$y = 1$ if EC > 3000 µS/cm\n$y = 0$ otherwise"]
for i, (x, s) in enumerate(zip(xs, t1)): block(x, by, bw, bh, s, fc=(keyf[0] if i == 2 else "white"))
for i in range(3): arrow((xs[i]+bw, by+bh/2), (xs[i+1], by+bh/2))

S2 = 406; stage(S2, 126, "Stage 2. Predictors known without sampling the target well", *tints[1]); by, bh = S2-96, 70; bw = 118; xs = [22, 152, 282, 412]
t2 = ["Location\nlatitude, longitude,\ndistance to sea,\nelevation", "Time\nyear and season\nof sampling", "Rainfall, 1995–2024\nrecent $P^{\\mathrm{rec}}$, mean $\\bar{P}$,\nratio $\\rho = P^{\\mathrm{rec}}/\\bar{P}$", "Neighbouring wells\n$m_i$, $w_i$, maximum,\nsaline share, $d_{i1}$, $d_{i5}$\n(training wells only)"]
for x, s in zip(xs, t2): block(x, by, bw, bh, s)
ox, ow = 556, 122; block(ox, by, ow, bh, "Predictor vector $\\mathbf{x}_i$\nof well $i$", fc=keyf[1])
busy = by - 12
for x in xs: line([(x+bw/2, by), (x+bw/2, busy)])
line([(xs[0]+bw/2, busy), (ox+ow/2, busy)]); arrow((ox+ow/2, busy), (ox+ow/2, by))

S3 = 250; stage(S3, 130, "Stage 3. Monte Carlo cross-validation", *tints[2]); by, bh = S3-88, 62; bw = 118; xs = [22, 156, 290, 424, 558]
t3 = ["Random partition\nof wells into\n70%, 10% and 20%", "Five classifiers\nfitted on the\ntraining wells", "Isotonic map $g$\nfitted on the\nvalidation wells", "Probability\n$\\hat{p} = g(s)$\nfor the test wells", "AUC, Brier score,\nECE and\ncapture $C(q)$"]
for i, (x, s) in enumerate(zip(xs, t3)): block(x, by, bw if i < 4 else 120, bh, s, fc=(keyf[2] if i == 3 else "white"))
for i in range(4): arrow((xs[i]+bw, by+bh/2), (xs[i+1], by+bh/2))
ly = by - 16; line([(xs[4]+60, by), (xs[4]+60, ly), (xs[0]+bw/2, ly)]); arrow((xs[0]+bw/2, ly), (xs[0]+bw/2, by))
ax.text((xs[0]+bw/2 + xs[4]+60)/2, ly-9, "repeated for 30 random partitions", fontsize=FS, ha="center", va="center", zorder=4)

S4 = 100; stage(S4, 92, "Stage 4. Monte Carlo risk simulation for the coastal belt", *tints[3]); by, bh = S4-84, 58
x1, w1 = 22, 150; block(x1, by+bh/2+2, w1, bh/2-2, "Bootstrap of wells, $M = 20$"); block(x1, by, w1, bh/2-2, "Rainfall year $h_t$, $D = 100$")
x2, w2 = 190, 104; block(x2, by, w2, bh, "Gradient boosting\nwith isotonic\nmap")
x3, w3 = 312, 116; block(x3, by, w3, bh, "Probabilities $\\hat{p}_i^{(m,t)}$\n2,000 for each\ncoastal well", fc=keyf[3])
x4, w4 = 446, 132; block(x4, by+bh/2+2, w4, bh/2-2, "Mean risk $R_i$"); block(x4, by, w4, bh/2-2, "5th–95th percentile range")
x5, w5 = 596, 84; block(x5, by, w5, bh, "Risk class\nlow, moderate\nor high")
arrow((x1+w1, by+bh*0.75+1), (x2, by+bh*0.75+1)); arrow((x1+w1, by+bh*0.25-1), (x2, by+bh*0.25-1)); arrow((x2+w2, by+bh/2), (x3, by+bh/2))
arrow((x3+w3, by+bh*0.75+1), (x4, by+bh*0.75+1)); arrow((x3+w3, by+bh*0.25-1), (x4, by+bh*0.25-1)); arrow((x4+w4, by+bh*0.75+1), (x5, by+bh*0.75+1))
for a_, b_ in ((S1-104, S2), (S2-126, S3), (S3-130, S4)): arrow((350, a_), (350, b_))
finish(fig, "Fig2_framework_v3.png", 6.5, bbox=None)
