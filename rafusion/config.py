"""Paths and per-building settings.

Set DATA_ROOT to the folder that holds the DADT dataset (Pantoja-Rosero et al., Zenodo 10.5281/zenodo.7767478)
unpacked as  DATA_ROOT/data/<building>/...  and  DATA_ROOT/images/<building>/...
and the 5_CB building of Pellis et al. (Data in Brief 2025) as  DATA_ROOT/5_CB/...
"""
import os

DATA_ROOT = os.environ.get("DATA_ROOT", os.path.expanduser("~/data/dadt"))
OUT_ROOT = os.environ.get("OUT_ROOT", "out")

BUILDINGS = {
    # data folder, image folder, metric scale (metres per reconstruction unit, from image GPS tags)
    "SELA": dict(data="p4_DADT_01_Parish_house_Sela", images="01_Parish_house_Sela", scale=13.089),
    "CH2": dict(data="p4_DT_LOD_06_Country_house_2", images="06_Country_house_2", scale=7.878),
}
# vertical direction used in the paper: geometry.up_vector() (negated mean camera y axis), rounded to 3 decimals
UP = {"SELA": [-0.054, -0.919, -0.389], "CH2": [-0.042, -0.988, -0.151]}

# fixed before evaluation
K_MAIN, PHI_MAIN = 1.5, 0.5          # resolution factor and vote fraction
K_GRID = [1.25, 1.5, 2.0, 3.0, 1e9]   # 1e9 = no resolution limit
PHI_GRID = [0.3, 0.5]
COS_MIN = 0.5                         # incidence <= 60 degrees
WALL_MAX_COS = 0.35                   # |n . up| < 0.35 -> wall vertex
PRED_LONG_SIDE = 2000                 # images are segmented at 2000 px on the long side
TOLS = (5, 10)                        # evaluation tolerances, display pixels (2400-px frame)


def out(*p):
    path = os.path.join(OUT_ROOT, *p)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path
