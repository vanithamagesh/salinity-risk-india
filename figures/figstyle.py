import glob as _glob
import json
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
CS = str(ROOT / "data")
DD = str(ROOT / "results" / "core")
MC = str(ROOT / "results" / "monte_carlo")
V = str(ROOT / "results" / "validation")
DATA_CSV = str(ROOT / "data" / "CGWB_wells_India_2019_2024_v1.csv")
OUT = ROOT / "figures" / "output"
OUT.mkdir(parents=True, exist_ok=True)
TMP = ROOT / "figures" / "output" / "_tmp"
TMP.mkdir(parents=True, exist_ok=True)

for f in _glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
    "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 600, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "stix", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "text.color": "black", "axes.labelcolor": "black",
    "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black"})

SEA, LAND = "#E6EEF5", "#F4F2EC"

FINAL = {
    "Fig1_literature_datasets_v4.png": "Fig01_literature_datasets.png",
    "Fig2_framework_v3.png": "Fig02_framework.png",
    "Fig3_wells_map_v3.png": "Fig03_wells_map.png",
    "Fig4_state_round_saline_v1.png": "Fig04_state_round_saline.png",
    "Fig5_classifier_partitions_v1.png": "Fig05_classifier_partitions.png",
    "Fig6_calibration_capture_tests_v9.png": "Fig06_calibration_capture_tests.png",
    "Fig7_risk_map_v4.png": "Fig07_risk_map.png",
    "Fig6_risk_distance_uncertainty_v3.png": "Fig08_risk_distance_uncertainty.png",
    "Fig11_mc_diagnostics_v8.png": "Fig09_mc_diagnostics.png",
    "Fig9_risk_surface_v7.png": "Fig10_risk_surface.png",
    "Fig10_priority_hex_v7.png": "Fig11_priority_hex.png",
    "Fig11_state_coast_profile_v7.png": "Fig12_state_coast_profile.png",
}
WANT = None

def apply_figure_style(**k):
    pass

def set_frame(*a, **k):
    pass

def panel_letter(*a, **k):
    pass

def render_check(*a, **k):
    return {}

def panel_crops(*a, **k):
    return {}

def land_patch(ax, box, fc=LAND, ec="#8C8C8C", lw=0.35, z=1):

    g = json.load(open(CS + "/ne_10m_land.geojson")); x0, x1, y0, y1 = box
    verts, codes = [], []
    for ft in g["features"]:
        geom = ft["geometry"]; polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            a = np.asarray(poly[0])[:, :2]
            if a[:, 0].max() < x0 - 2 or a[:, 0].min() > x1 + 2 or a[:, 1].max() < y0 - 2 or a[:, 1].min() > y1 + 2:
                continue
            for ring in poly:
                r = np.asarray(ring)[:, :2]; verts += r.tolist(); codes += [MPath.MOVETO] + [MPath.LINETO] * (len(r) - 2) + [MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), fc=fc, ec=ec, lw=lw, zorder=z))
    ax.set_facecolor(SEA); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))

def geo_ticks(ax, xs, ys, labely=True):
    ax.set_xticks(xs); ax.set_xticklabels([f"{v}°E" for v in xs]); ax.set_yticks(ys); ax.set_yticklabels([f"{v}°N" for v in ys] if labely else [])
    ax.tick_params(length=2.5, direction="out")

def finish(fig, name, final_w=None, bbox="tight"):

    target = FINAL.get(name)
    if target is not None and (WANT is None or target == WANT):
        fig.savefig(OUT / target, dpi=600, bbox_inches=bbox)
        print("saved", OUT / target)
    plt.close(fig)
