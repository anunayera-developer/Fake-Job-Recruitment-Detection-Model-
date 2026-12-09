# Research Methodology and Evidence Boundaries

## Research question

Can chi-square feature selection reduce the sparse TF-IDF representation for recruitment-fraud detection while retaining useful fraud-class performance and reducing inference artifact size?

## Data and targets

The EMSCAD-style dataset is used only for the binary `fraudulent` outcome. The URL dataset is used only for a separate phishing outcome. The URL label mapping used in experiments (0 phishing, 1 legitimate) was inferred from class examples and feature behavior; the official label definition was not included in the workspace and must be confirmed before external deployment. No cross-dataset training or target substitution is performed.

The job corpus has 17,880 records, 18 columns, 866 positive fraud labels (4.84%), 70,106 missing cells, and no exact duplicate rows. Text fields are lowercased, HTML entities decoded, tags removed, and whitespace normalized. Negations, currency, digits, email addresses, and URLs are retained. Empty optional fields contribute no text. Word unigram/bigram TF-IDF is fit within the development split. The labels are stratified into 60% train, 20% validation, and 20% test using seed 42. Class weighting is applied within model training.

## Feature selection protocol

The maximum 80,000-term TF-IDF vocabulary and chi-square scores are fit on the training partition only. Four budgets (25%, 50%, 75%, 100%) are scored on validation. The selected budget is the smallest with validation F1 no more than 0.005 below the maximum. The vectorizer and selector are refit on train plus validation for final export; the test set is evaluated once after selection. The compact model stores only selected vocabulary terms. The full model remains a separate baseline.

This procedure addresses direct test-set selection leakage. It is a single fixed holdout experiment, not nested cross-validation; reported values are not estimates across seeds or a guarantee of population performance. Model thresholds are the standard classifier threshold and are not calibrated for operational costs.

## Implemented comparisons

- Text representation: word-level TF-IDF with 1- and 2-grams, sublinear term frequency, `min_df=2`, maximum 80,000 terms.
- Classifiers: class-weighted logistic regression, Multinomial Naive Bayes, and class-weighted Linear SVM on the full representation; logistic regression on full and optimized feature budgets.
- Structured-job comparison: engineered text lengths/counts, flags, and capped categorical job attributes; Logistic Regression, Random Forest, and XGBoost are evaluated independently of the text-only feature-budget comparison.
- Structured feature methods: training-only correlation pruning, chi-square, mutual information, L1, RFE, random-forest importance, validation permutation importance, validation SHAP summaries, and PCA on numeric engineered features.
- URL representation: 19 structural numerical features plus TLD, all computed only from the provided URL; standardized numeric features and one-hot TLD are fit inside a pipeline. No page is fetched.
- Evaluation: accuracy, precision, fraud/phishing recall, F1, ROC-AUC, PR-AUC, confusion matrix, false-positive/negative rates, timing, feature count, and serialized model size.
- Explanations: local linear-model token contributions are returned for text. They describe model behavior and are not causal evidence or proof of fraud.
- Documents: image OCR and PDF extraction are preprocessing paths into the text model, not image/PDF classifiers. OCR prefers Tesseract and falls back to EasyOCR; EasyOCR's English weights download on first use.

## Verified result for this run

The recorded test split contains 3,576 job ads, including 173 fraud examples. Full text model: 80,000 features; accuracy 0.9857, precision 0.8081, fraud recall 0.9249, F1 0.8625, ROC-AUC 0.9940, PR-AUC 0.9519; serialized artifact approximately 1.80 MB. Optimized model: 40,000 features; accuracy 0.9841, precision 0.7843, fraud recall 0.9249, F1 0.8488, ROC-AUC 0.9940, PR-AUC 0.9506; serialized artifact approximately 0.87 MB. Thus this split shows a 50% feature reduction and 51.9% artifact-size reduction, unchanged fraud recall, and lower F1 by 0.0137. It does not show maintained F1 within the stated half-point tolerance on the test set, nor improved classification performance. Training timings are machine/cache dependent; compact vocabulary refitting takes extra time in this implementation.

The URL test split contains 47,159 records. At the inferred label mapping, the independent model achieved accuracy 0.9844, precision 0.9866, phishing recall 0.9769, F1 0.9817, ROC-AUC 0.9976, and PR-AUC 0.9977. These URL data results do not establish recruitment-fraud performance.

The separate structured-feature test experiment used the same 3,576-record job test split and 177 engineered/categorical inputs. Random Forest achieved accuracy 0.9771, precision 0.8138, fraud recall 0.6821, F1 0.7421, ROC-AUC 0.9828, PR-AUC 0.8385, and an 8.33 MB serialized bundle. XGBoost achieved accuracy 0.9253, precision 0.3865, fraud recall 0.9249, F1 0.5451, ROC-AUC 0.9766, and PR-AUC 0.7791. Structured logistic regression achieved F1 0.3905. On this split, correlation pruning retained 173 inputs and yielded F1 0.3915; chi-square and mutual information each selected 60 inputs and yielded F1 0.3251 and 0.3402. Random-forest importance selected 89 inputs (F1 0.3748), RFE selected 30 (F1 0.2169), permutation importance selected 60 (F1 0.3486), and numeric-only PCA used 16 components (F1 0.2522). The L1 selector selected 89 features but did not converge; its F1 0.3773 is recorded as tentative and should not be treated as conclusive. These structured representations are not directly comparable in feature count to TF-IDF terms.

Figures and full metrics are generated under `reports/generated/`. All numeric results should be regenerated after changing the seed, split, package versions, or source CSVs.

## Base paper and research claims

The requested base paper was not provided. Its dataset, methods, results, limitations, and cited research cannot be verified here; no claim of reproduction or literature-review coverage is made. Add the paper and its bibliography before writing a comparison against it or presenting a complete literature review.

## Not implemented or not verifiable

- No labeled screenshot/image corpus or paired job-text/URL/image examples were supplied. Supervised image classification and learned multimodal fusion are not possible from current data.
- Multimodal output is a collection of separate model signals; there is no fused fraud probability or calibrated combined risk score.
- The structured L1 selector emitted a convergence warning and is marked non-converged in the report; its feature subset/score is tentative. RFECV, character n-grams, and nested CV are not included. The structured feature study is distinct from selecting terms in the sparse TF-IDF text model.
- BERT/DistilBERT was not run. `transformers` was absent in the environment and this run used CPU-only evaluation; no claim is made that transformer results are available.
- A local SQLite account/session/role, private-history, and admin API/UI path is implemented. Email reset delivery requires SMTP configuration. This is not production-hardened; rate limiting, deployment threat modeling, operational monitoring, and model calibration remain outstanding.
- API uploads are bounded and held in memory; they are not saved to disk. Uploaded bytes are validated as an image/PDF before parsing, and remote URLs are never fetched.
- Tesseract is absent, but EasyOCR was installed and exercised on a generated screenshot; extracted text was passed through the text model. Digitally generated PDF extraction and scanned-page OCR fallback use the same path.

## Reference integrity

No references are listed because no source paper or bibliography was present to verify. Do not populate a literature review with invented citations. Use the actual base paper and primary sources before submitting the academic report.
