# Day 20 — Inspect glass bottle images and verify results

## MVTec AD glass bottle inspection

Obtain the [official MVTec AD dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) under its noncommercial terms. Extract the glass bottle category outside Git. Keep all images, masks, weights and NPZ artifacts local. The scripts require the original split and use no synthetic fallback.

Tested with Python 3.12.16, PyTorch 2.16.0+cpu and torchvision 0.29.2+cpu. The first use of ResNet18 downloads ImageNet weights unless cached.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pillow scikit-learn streamlit
```

Run each step from its repository root.

- [Day 18](https://github.com/10ASB/day18-capstone-build) — Run `python lab.py /path/to/bottle` to audit images and masks. Run `python practical.py /path/to/bottle` to create `mvtec_features.npz`. The folder must contain the official train, test and ground_truth directories. The extractor checks image counts and duplicate pixels.
- [Day 19](https://github.com/10ASB/day19-capstone-evaluation) — Run `python practical.py ../day18-capstone-build/mvtec_features.npz` to write `mvtec_model.npz`. Run `python lab.py` to inspect distances by defect type.
- [Day 20](https://github.com/10ASB/day20-final-demo) — Copy `mvtec_model.npz` from Day 19 into the Day 20 checkout. Run `python practical.py /path/to/bottle` to recompute and compare all 83 scores. Run `python lab.py` for JSON or `python -m streamlit run practical.py` for the dashboard.

### Method and measured results

A frozen ImageNet ResNet18 provides layer 2 and 3 features on a 14×14 grid. Each patch is compared with normal examples at the same position. The score averages the three largest patch distances. Higher means more unusual. Masks are checked only for data integrity.

Of 209 good training images, 169 form the reference bank and 40 calibrate the threshold (seed 42). The upper 95th percentile using NumPy's higher rule gave 0.06938789. Only scores above the threshold trigger a defect flag. The threshold was fixed before scoring the 83 official test images.

| Group | Test images | Flagged |
|---|---:|---:|
| Good | 20 | 0 |
| Broken large | 20 | 20 |
| Broken small | 22 | 22 |
| Contamination | 21 | 21 |

Image-level accuracy, anomaly precision, recall, F1 and ROC AUC were all 1.00 on this split. Recomputing from all 83 images matched the saved scores. This is a new benchmark run using aligned top-down images. It does not reproduce a previous supervised split or establish performance under other lighting, cameras or defect types. No pixel-level localization metric was evaluated.

