# Model card | RBF SVM v0.1
**Status:** offline proof of concept; no deployment approval.

## Model details
RBF SVC, C=5, gamma=scale (default), probability=True, random_state=42; StandardScaler fitted inside the training pipeline. Selected among four predefined configurations by training-only mean 5-fold macro F1. Predicts integers 0–9 from a 64-feature image; confidence is the predict_proba value assigned to the predicted class, not a validated probability of correctness.

## Intended and excluded use
Educational evaluation of single isolated handwritten digit recognition, illustrating trustworthy ML practices. Not for processing actual financial, legal, medical, identity, or administrative records without validation; not a full OCR system or a replacement for human verification.

## Data and evaluation
See data quality document and run_manifest.json. 1,437 train / 360 internal holdout, 1,797 total. The dataset is the sklearn subset of the UCI original test partition, not the full benchmark. No writer or demographic IDs. No claim of fairness across groups or novel writers. CV macro F1 97.98% (SD 0.70 pp); clean holdout macro F1 98.05%, accuracy 98.06%. Seven incorrect predictions before review.

## Human review simulation
OOF policy cutoff 0.87 (minimum target 80% training coverage); accept if confidence >= cutoff, else send to human. Clean holdout: 319 accepted with 0 observed errors; 41 referred. No human reviewers or review accuracy measured. Under noise all 360 referred; under shift 344 referred. This may overwhelm staff. Referrals require manual verification and must not be treated as correct predictions.

## Release gates (illustrative, predefined)
| Gate | Target | Observed | Decision |
|---|---:|---:|---|
| Clean macro F1 | ≥95% | 98.05% | Pass |
| Clean coverage | ≥80% | 88.61% | Pass |
| Clean accepted accuracy | ≥99% | 100% (319 cases) | Pass |
| Worst scenario macro F1 | ≥85% | 2.39% | Fail |

**NO GO:** maintain offline status. Even all passes would not establish production readiness.

## Governance risk register
| Risk | Evidence | Proposed mitigation | Responsible role |
|---|---|---|---|
| Input shift | stress failure | evaluate preprocessing and augmentation on new development data; group-held-out external evaluation | ML engineer |
| Review capacity | 100% referred with simulated noise | queue capacity, outage procedure, service-level tests, operator training | process owner |
| Misleading confidence | no external calibration | reliability/calibration evaluation and cutoff validation on fresh data | model validator |
| Writer overlap | writer IDs absent | obtain independently sampled writers and device groups | data steward |
| Misinterpretation of XAI | patch perturbations, pixel dependence | explain limitations, validate local examples with reviewers | validator |
| Sensitive records | no production data used | minimize retention, access control and provenance review | governance lead |

Roles are recommendations, not appointed personnel.

## Monitoring and change control
For an external pilot, log model version, input-quality indicators, predicted class, review flag and independently verified labels where authorized. Track weekly macro F1, per-class recall, acceptance coverage, accepted error rate, queue size, and drift in input distributions by device/writer group where legitimate. Disable automation if confidence or image quality drops, review queue exceeds agreed capacity, or externally measured metrics fail agreed gates. Document incident and rollback; do not tune against the current holdout. Approve new data and model through independent review and versioned sign-off. No live monitoring implemented.

## Explainability and limitations
Grouped permutation and local occlusion are model-agnostic diagnostics; no causal attribution or calibrated error guarantee. Stress transformations are synthetic and correlated with clean examples. Sample-level internal split is not writer-independent. Release gates are illustrative, not a regulatory standard.
