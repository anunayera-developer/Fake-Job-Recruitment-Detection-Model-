# Reproducible Experiment Findings

Generated from held-out predictions by `scripts/plot_experiments.py`; metrics are specific to the recorded random seed and split.

## EMSCAD Text

| Model | Features | Accuracy | Precision | Fraud recall | F1 | ROC-AUC | PR-AUC | Train seconds | Model bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 80,000 | 0.9857 | 0.8081 | 0.9249 | 0.8625 | 0.9940 | 0.9519 | 12.84 | 1,803,113 |
| Optimized | 40,000 | 0.9841 | 0.7843 | 0.9249 | 0.8488 | 0.9940 | 0.9506 | 20.04 | 866,397 |

Full-feature classifier comparison (same held-out records):

| Classifier | Accuracy | Precision | Fraud recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic regression | 0.9857 | 0.8081 | 0.9249 | 0.8625 | 0.9940 | 0.9519 |
| multinomial naive bayes | 0.9617 | 0.8750 | 0.2428 | 0.3801 | 0.9329 | 0.5970 |
| linear svm | 0.9936 | 0.9747 | 0.8902 | 0.9305 | 0.9940 | 0.9715 |

## Structured EMSCAD Experiments

These experiments use engineered lengths/counts, flags, and encoded job fields; their feature counts are not comparable to TF-IDF term counts.

| Classifier | Features | Accuracy | Precision | Fraud recall | F1 | ROC-AUC | PR-AUC | Train seconds | Model bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic regression | 177 | 0.8708 | 0.2530 | 0.8555 | 0.3905 | 0.9310 | 0.4957 | 0.16 | 13,669 |
| random forest | 177 | 0.9771 | 0.8138 | 0.6821 | 0.7421 | 0.9828 | 0.8385 | 0.85 | 8,330,121 |
| xgboost | 177 | 0.9253 | 0.3865 | 0.9249 | 0.5451 | 0.9766 | 0.7791 | 0.45 | 280,112 |

Structured feature-selection comparison:

| Method | Converged | Features | Fraud recall | F1 | ROC-AUC | PR-AUC | Model bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chi square | True | 60 | 0.8324 | 0.3251 | 0.9193 | 0.4169 | 1,402 |
| mutual information | True | 60 | 0.8555 | 0.3402 | 0.9245 | 0.4658 | 1,402 |
| l1 embedded | False | 89 | 0.8439 | 0.3773 | 0.9319 | 0.4943 | 1,634 |
| random forest importance | True | 89 | 0.8613 | 0.3748 | 0.9306 | 0.5018 | 1,634 |
| rfe linear svm | True | 30 | 0.8092 | 0.2169 | 0.8535 | 0.2306 | 1,162 |
| correlation pruning | n/a | 173 | 0.8555 | 0.3915 | 0.9310 | 0.4939 | 13,449 |
| permutation importance | True | 60 | 0.8555 | 0.3486 | 0.9182 | 0.4525 | 1,402 |
| pca numeric only | n/a | 16 | 0.7399 | 0.2522 | 0.8247 | 0.2298 | 5,778 |

XGBoost: trained. SHAP: computed on 100 validation records. The permutation and SHAP feature rankings use validation records; test scores are reported only after their feature sets are fixed.
Selector convergence warnings: l1_embedded; do not treat warned selectors as conclusive.


The validation rule selected 50% of the feature budget. The optimized test model reduced selected terms by 50.0% and serialized size by 51.9%. Held-out fraud recall changed by +0.0000; F1 changed by -0.0137. This is a trade-off, not evidence of improved performance. The run's training-time figures include the vectorizer and selector setup; timings are machine- and cache-dependent.

## Independent URL Task

| Records tested | Accuracy | Precision | Phishing recall | F1 | ROC-AUC | PR-AUC | Features | Model bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 47,159 | 0.9844 | 0.9866 | 0.9769 | 0.9817 | 0.9976 | 0.9977 | 20 | 10,820 |

This task predicts phishing risk from URL-derived structural features only. The label mapping was inferred from examples and requires source-documentation confirmation. URL scores do not classify a job advertisement as fraudulent.

## Limits

One stratified holdout split is not a nested-CV estimate. The structured study covers selected filter, wrapper, embedded, permutation, SHAP, and PCA methods but does not establish global optimality. BERT/DistilBERT was not run; no paired multimodal labels or screenshot training data were available. OCR uses the EasyOCR fallback in this environment.
