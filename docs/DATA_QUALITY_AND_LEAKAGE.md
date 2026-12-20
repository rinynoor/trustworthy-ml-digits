# Data quality and leakage control

Dataset: scikit-learn load_digits (UCI Optical Recognition of Handwritten Digits subset). 1,797 × 64; grayscale values 0–16; label 0–9. Full original UCI dataset has 5,620 instances; this study re-splits the 1,797-record bundled portion. No CSV or private records were uploaded.

| Check | Verified result |
|---|---|
| Shape | 1,797 rows × 64 features |
| Valid finite range | 0–16 |
| Missing values | 0 |
| Exact duplicate images | 0 |
| Train / holdout | 1,437 / 360 |
| Overlap in row IDs / exact image hashes | none |
| Target separation | y separate from X |
| Scaler fit scope | fold training only; final fit on full training |
| Model selection | training-only fixed five-fold comparison |
| Review threshold | OOF training predictions only |
| Holdout use | evaluation and post-lock explanations/stress only |
| Writer/device-level leakage | cannot rule out without group IDs |
| Dataset fingerprint | f6d9e39f37dc45d327f6db33428ee58970ccceabb2535a5c179de35886b70443 |

No arbitrary outlier deletion, imputation, feature scaling before splitting, synthetic oversampling, or optimization on the holdout. The review policy may be optimistic on training OOF due to reusing the folds used to select the winning model; holdout outcomes reported separately. Exact hash checks do not rule out near-duplicates or related handwriting. Dataset provenance is public; no data from student coursework is included. See split_manifest.csv and run_manifest.json for audit evidence.

References: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html ; https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits ; https://scikit-learn.org/stable/common_pitfalls.html
