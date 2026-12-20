# Beyond 98% Accuracy: What a Handwritten Digit Classifier Taught Me About Trustworthy Machine Learning

*An independent, AI-assisted experiment in leakage prevention, explainability, robustness and human review.*

A model that performs well on familiar benchmark data can still be unsuitable for a real business process. I wanted to explore this gap through a small but reproducible document-digitization proof of concept, connecting software engineering evaluation with AI governance.

[Insert results/01_training_examples.png — training examples from the public benchmark.]

## An experiment with a deliberately limited scope

The project uses the scikit-learn bundled subset of the UCI Optical Recognition of Handwritten Digits dataset: 1,797 examples, each a grayscale 8×8 matrix of pixel intensities. It is not full-page OCR and does not use real organizational documents. The subset is the original UCI test partition, so the new split is an internal experiment rather than a comparable external benchmark.

The data quality checks found no missing values or exact duplicate images. A stratified split reserved 360 examples for a final holdout, with 1,437 used for development. I designed the workflow to keep the target separate and fit scaling within each training fold, using a pipeline. Writer IDs were not available, so the study does not prove performance on unseen writers.

## Model selection: performance with reproducibility

Four predefined configurations were compared using stratified five-fold cross-validation and macro F1, which weights each digit class equally. The RBF support vector machine achieved mean macro F1 of 97.98% (SD 0.70 percentage points), followed by random forest at 97.62%, logistic regression at 96.79%, and the majority baseline at 1.83%.

[Insert results/03_cv_comparison.png — mean macro F1 and fold variability.]

On the held-out 360 images, the selected model reached 98.06% accuracy and 98.05% macro F1. Seven predictions were incorrect. The test partition was not used to choose the model or the review cutoff.

[Insert results/04_confusion_matrix.png — held-out confusion matrix.]

## Explaining what the model relies on

Instead of treating the classifier as a black box, the experiment shuffled 2×2 image patches across held-out examples and measured the macro F1 drop, repeating each permutation eight times. A local occlusion experiment examined how blocking patches affected confidence for the originally predicted digit on the first held-out example.

[Insert results/05_explainability.png — global patch reliance, example digit and local occlusion.]

These techniques offer evidence about model behavior, not causal explanations. Correlated pixels and unrealistic occlusion patterns can affect interpretations. This is one reason explainability should be coupled with methodological caveats.

## High accuracy was not the end of the story

I used training-only out-of-fold predictions to select a confidence cutoff of 0.87, with the goal of retaining at least 80% coverage on those predictions. On the clean holdout, the policy accepted 319 of 360 cases (88.61%) and referred 41 cases for human verification. None of those 319 accepted predictions were incorrect in this sample. This does not guarantee perfect future predictions; the confidence score was not independently calibrated.

Then the same locked model faced two simulated input shifts:

| Input scenario | Macro F1 | Review referrals |
|---|---:|---:|
| Clean | 98.05% | 41/360 |
| Gaussian noise (SD 3 intensity units) | 2.39% | 360/360 |
| One-pixel right shift | 28.28% | 344/360 |

[Insert results/06_robustness.png — fixed-model stress evaluation.]

The model struggled dramatically in the stress conditions. Although the review policy rejected most or all of the uncertain cases, an operational system that refers almost every image would not deliver an acceptable level of service. Synthetic corruptions are not real scanner evidence; they are a meaningful prompt for further validation.

## Governance: a decision, not a slogan

The prototype passed the illustrative clean-data gates but failed the predefined worst-stress macro F1 gate of 85%. The decision was to keep it offline. Before deployment I would need independently sampled writer and device groups, calibrated confidence, capacity testing for review queues, access controls for actual records and documented model change approvals.

The evidence package includes the notebook, CSV metrics, split manifest, dataset checksum, charts and model card. AI helped generate code and documentation; the experiment was run and its results verified in a local Python environment. This does not imply that a live system was implemented.

## What comes next

I would investigate sensitivity to image normalization and low-variance pixels, test augmentation with new development data, and evaluate revised approaches on a fresh external dataset. The wider lesson is that responsible model assessment includes the courage to decide not to deploy.

**Repository:** [replace with actual public GitHub URL after upload and review]

References: [scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), [UCI dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html), [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html).

*Draft for Riny Nurhajati: review the notebook and rerun independently before publishing this first-person account.*
