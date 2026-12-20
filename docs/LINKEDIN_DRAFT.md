# LinkedIn draft — publish after personal review and rerun

**98% accuracy. Would I deploy the model? Not yet.**

As someone with a background in software engineering and IT project delivery, I am exploring how machine learning evaluation can be connected with practical AI governance.

In an independent, AI-assisted data science project using 1,797 public handwritten-digit images, I examined four classifiers through leakage-aware preprocessing and stratified five-fold cross-validation.

The selected RBF SVM achieved:
- 98.06% accuracy and 98.05% macro F1 on a 360-image internal holdout.
- 319 accepted predictions with zero observed errors; 41 referred for human review using a training-derived cutoff.

However, simulated noise and a one-pixel shift reduced macro F1 to 2.39% and 28.28%, respectively. The review workload rose dramatically. The prototype failed the robustness gate and remains offline.

This experiment reinforced an important point: accuracy is only part of model quality. Reproducibility, explainability, input robustness and documented governance decisions also matter.

The project includes a Google Colab notebook, experimental results, patch-based explainability and a model card.

GitHub: [insert actual public repository URL]
Medium: [insert actual published article URL]

#TrustworthyAI #MachineLearning #AIGovernance #DataScience #SoftwareEngineering #ExplainableAI

Suggested attachment: results/06_robustness.png (or the CV and robustness charts together).
