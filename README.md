# Trustworthy ML for Handwritten Digit Recognition

**Independent professional portfolio project — Riny Nurhajati**  
Research prototype • AI-assisted implementation • Offline evaluation only

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rLgGWwIyu0KO-9f_fcFq_Iw0FhzNXH0_?usp=sharing)

## Why this project?

A document-digitization system may read handwritten numbers accurately under familiar conditions yet fail when inputs shift. This project investigates model selection, reproducibility, leakage-aware evaluation, explainability and a simulated human-review policy together rather than treating classification accuracy as the only measure of success.

It is an independent experiment using a different dataset and problem from TI236 customer-churn coursework. No student code, report or submission is included. The initial implementation and writing were AI-assisted; reproduce and review the artifacts before presenting them as personal practical experience.

## At a glance

![Handwritten examples](results/01_training_examples.png)

- Dataset: 1,797 grayscale 8×8 digit images, 64 pixels, 10 classes, from scikit-learn's bundled UCI subset.
- Internal split: 1,437 training / 360 held-out; seed 42; stratified five-fold CV on training only.
- Selection: mean macro F1; no hyperparameter search. Standardization inside pipeline.
- Governance: OOF confidence cutoff, human-review simulation, fixed release gates, stress test.
- No missing values or exact duplicate images; no writer IDs, so writer-level overlap cannot be ruled out.

## Results

| Model | Mean CV macro F1 | SD across 5 folds |
|---|---:|---:|
| RBF SVM (selected) | 97.98% | 0.70 pp |
| Random forest | 97.62% | 1.09 pp |
| Logistic regression | 96.79% | 0.81 pp |
| Majority dummy | 1.83% | 0.003 pp |

![CV scores](results/03_cv_comparison.png)

Selected model on the clean holdout: **98.06% accuracy, 98.05% macro F1** (360 images). Confidence cutoff 0.87, selected from training-only OOF results, accepted 319 images (88.61%) with zero observed errors and routed 41 for human review. Zero observed errors is not a guarantee; confidence is not independently calibrated.

| Scenario | Accuracy | Macro F1 | Accepted / 360 | Accepted accuracy |
|---|---:|---:|---:|---:|
| Clean | 98.06% | 98.05% | 319 | 100% |
| Gaussian noise, SD 3 | 10.28% | 2.39% | 0 | N/A |
| Right shift, 1 pixel | 31.67% | 28.28% | 16 | 100% |

![Stress test](results/06_robustness.png)

**Release decision: offline only.** The model fails the illustrative 85% worst-case macro F1 gate. The review policy also becomes operationally impractical under shift; accepting nothing is not a successful service. Low-variance pixels and scaling are possible factors for future investigation, not demonstrated causes. A new independently labeled test set would be needed to evaluate any revised model.

## Explainability

![Global patch permutation and local occlusion](results/05_explainability.png)

Global explanation: eight repeated joint permutations of each 2×2 region measure the reduction in macro F1. Local explanation: occluding individual regions of the first held-out example measures change in confidence for the originally predicted class. These are model-behavior diagnostics, not causal explanations; feature correlations and unrealistic perturbations can affect them.

## Reproduce

### Option A — Google Colab (no account integration required for this package)
1. Visit https://colab.research.google.com/.
2. File → Upload notebook → select `Riny_Trustworthy_ML_Digits.ipynb`.
3. Runtime → Run all (CPU). The built-in dataset needs no CSV download.
4. Check the displayed results and the `results/` folder in Colab's Files panel. Export the notebook and results before the runtime expires.

### Option B — local Python
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiment.py
```
Verified environment: Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8. Colab's installed versions can differ; compare `results/run_manifest.json` before interpreting small differences.

## Evidence and governance

- `experiment.py` — standalone source, same cells as notebook.
- `results/` — CV folds, holdout predictions, class metrics, explanations, stress results, split manifest, SHA256 dataset fingerprint, figures, execution log and reproducibility check.
- `docs/MODEL_CARD.md` — intended use and release limitations.
- `docs/DATA_QUALITY_AND_LEAKAGE.md` — data lineage and leakage controls.
- `docs/PUBLISHING_GUIDE.md` — GitHub and publication checklist.
- `docs/MEDIUM_DRAFT.md` and `docs/LINKEDIN_DRAFT.md` — draft content, not yet published.

## Sources

- scikit-learn: [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
- E. Alpaydin and C. Kaynak: [Optical Recognition of Handwritten Digits, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), 1998. UCI dataset contains the original partitions; sklearn provides only the 1,797-record subset.
- scikit-learn: [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html).
- scikit-learn: [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html).

No raw dataset redistributed. The included illustrative charts derive from the public benchmark; retain dataset attribution. Source license is intentionally not assigned until the project owner approves publication terms.
