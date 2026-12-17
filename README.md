# Resolution-aware multi-view fusion of crack maps on photogrammetric meshes

Code, trained network and crack tracings for the paper

> Aziz O, Mendes N. *Resolution-aware multi-view fusion of deep-learning crack maps on photogrammetric models of
> earthquake-damaged masonry buildings.* Submitted to Automation in Construction.

A U-Net segments cracks in every photograph of a photogrammetric survey. The predictions are projected onto the
mesh vertices, and a view may vote on a vertex only if it samples that vertex within a factor *K* of the finest
sampling any view achieves there (resolution-aware fusion). The 24 photographs traced by hand are held out of the
fusion and used only for evaluation.

## Contents

| Path | What it is |
| --- | --- |
| `rafusion/` | Library: cameras, mesh, projection, visibility, surface GSD, fusion rules, network inference |
| `scripts/segment.py` | Step 1: crack probability maps of every posed image |
| `scripts/fuse.py` | Steps 2–5: projection, visibility, plain vote and resolution-aware vote on the mesh |
| `scripts/evaluate.py` | Scores all methods against the hand tracings of held-out photographs |
| `scripts/summarize.py` | Tables 3–5 and the per-photograph comparison |
| `scripts/agreement.py` | Agreement between the two annotators (Section 5.3) |
| `scripts/false_alarm_5cb.py` | False alarms on the crack-free building 5_CB (Section 6.2) |
| `scripts/render_maps.py` | Figures 2 and 4 |
| `scripts/train.py` | Training of the network |
| `weights/model_topo.pt` | Trained network (U-Net, ResNet-18 encoder, 4 epochs), 57 MB: download it from the [latest release](../../releases/latest) or the Zenodo record and place it in `weights/` |
| `tracings/gt_first.json` | Crack tracings of 24 photographs by the first annotator |
| `tracings/gt_second.json` | Tracings of 6 of them by the second annotator |
| `results/train_log.txt` | Training log of the published network |

Tracings are polylines in the pixels of a 2400-px-wide display copy of each photograph
(`orig_w / w` converts to original pixels). Each line has type `crack` or `unsure`.

## Installation

Python 3.10 or later. No GPU is needed.

```bash
pip install -r requirements.txt
```

## Data

The images, camera poses and meshes are not redistributed here. Download:

1. **DADT dataset** (Pantoja-Rosero, Beyer, Achanta, 2023), https://doi.org/10.5281/zenodo.7767478.
   Unpack so that `DATA_ROOT/data/p4_DT_LOD_06_Country_house_2/` and `DATA_ROOT/images/06_Country_house_2/`
   exist (same for `p4_DADT_01_Parish_house_Sela` / `01_Parish_house_Sela`).
2. **5_CB building** of the heritage dataset of Pellis et al. (Data in Brief 2025, https://doi.org/10.1016/j.dib.2025.111661),
   unpacked as `DATA_ROOT/5_CB/`. Needed only for the false-alarm test.
3. For training only: the **TOPO-Loss dataset** (https://doi.org/10.5281/zenodo.6769028) and the masonry crack
   dataset of Dais et al. (2021).

```bash
export DATA_ROOT=/path/to/data      # folder holding data/, images/ and 5_CB/
export OUT_ROOT=out                 # where results are written
```

## Reproducing the paper

```bash
# 1. crack maps (about 10 s per image on 4 CPU threads; 450 images)
python scripts/segment.py CH2  weights/model_topo.pt
python scripts/segment.py SELA weights/model_topo.pt

# 2. fusion with the 24 traced photographs held out
python scripts/fuse.py CH2  tracings/gt_first.json
python scripts/fuse.py SELA tracings/gt_first.json

# 3. evaluation and tables
python scripts/evaluate.py CH2  tracings/gt_first.json --figs
python scripts/evaluate.py SELA tracings/gt_first.json --figs
python scripts/summarize.py CH2 SELA

# 4. agreement between annotators
python scripts/agreement.py tracings/gt_first.json tracings/gt_second.json

# 5. false alarms on the crack-free building
python scripts/false_alarm_5cb.py segment weights/model_topo.pt
python scripts/false_alarm_5cb.py fuse

# 6. maps of all photographs fused (Fig. 2) and renderings
python scripts/fuse.py CH2 && python scripts/render_maps.py CH2 210
python scripts/fuse.py SELA && python scripts/render_maps.py SELA 30
python scripts/render_maps.py 5CB 30
```

`summarize.py` prints, for the 24 held-out photographs (pooled, tolerance 5 px):

| Method | P | R | F1 | F1 (10 px) |
| --- | --- | --- | --- | --- |
| 2D prediction | 0.779 | 0.462 | 0.580 | 0.661 |
| Single-image projection | 0.658 | 0.496 | 0.566 | 0.652 |
| Plain vote | 0.837 | 0.217 | 0.345 | 0.405 |
| Resolution-aware fusion (K = 1.5, φ = 0.5) | 0.672 | 0.530 | 0.593 | 0.675 |

and the per-photograph difference between resolution-aware fusion and single-image projection
(mean +0.018, 14 of 22 photographs, bootstrap 95% CI −0.019 to +0.052). `agreement.py` gives F1 = 0.65, 0.72
and 0.78 at 3, 5 and 10 px. These numbers were reproduced with this code from the original predictions.

Fusion of one building with hold-out takes about 40 s (country house, 145 views) and 100 s (parish house,
281 views) on a laptop CPU.

## Method settings

All settings are in `rafusion/config.py` and were fixed before evaluation: resolution factor K = 1.5, vote
fraction φ = 0.5, incidence ≤ 60°, wall vertices |n·u| < 0.35, z-buffer cell w/480 px with 1% depth tolerance,
images segmented at 2000 px on the long side. The metric scale of each reconstruction (13.089 and 7.878 m per unit)
was estimated from the GPS positions stored in the image metadata.

## Citation

If you use this code or the tracings, please cite the paper above and this archive (see `CITATION.cff`).

## Licence

Code: MIT (see `LICENSE`). Tracings: CC BY 4.0. The trained weights are released under CC BY 4.0 for research
use; they were trained on the TOPO-Loss dataset and the dataset of Dais et al., whose own terms also apply.
