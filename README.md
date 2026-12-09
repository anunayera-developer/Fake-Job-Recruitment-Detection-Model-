# JobShield AI Research Project

This repository starts an evidence-based study of feature-efficient recruitment fraud detection. It keeps the Employment Scam Aegean (EMSCAD) task separate from PhiUSIIL URL phishing classification. The current workspace contains the original CSVs at its root; scripts refer to them there and do not duplicate or modify them.

## Verified inputs

- `fake_job_postings.csv`: 17,880 records, 18 columns, target `fraudulent`; 17,014 genuine and 866 fraudulent records. No duplicate rows were found. Missingness is concentrated in optional job fields.
- `PhiUSIIL_Phishing_URL_Dataset.csv`: 235,795 records, 56 columns, target `label`; 100,945 label-0 and 134,850 label-1 records. No missing or duplicate rows were found. Example URLs and page attributes suggest label 0 is phishing and label 1 is legitimate; the source label documentation was not supplied, so confirm this mapping against the dataset's official documentation before external use.

The named base research paper and any other reference papers were not present in the workspace. Its methodology cannot yet be reproduced or attributed. The project must not claim otherwise.

## Initial setup

Use Python 3.10+ and install dependencies with `python -m pip install -r requirements.txt`. OCR prefers the Tesseract executable when available and falls back to EasyOCR; EasyOCR downloads English model weights on its first use.

## Workflow

```powershell
python scripts/inspect_datasets.py
python scripts/train_text.py
python scripts/train_url.py
python scripts/advanced_feature_study.py
python -m pytest
python -m backend.create_admin
run_jobshield.bat
```

Create the first administrator through the interactive CLI; public registration can only create normal users. The CLI prompts for the admin email/name/password. Run a Jupyter server with `jupyter lab` to open the six notebooks. The batch launcher probes ports 8000-8010 and prints the URL it selected. API routes are documented at `/docs` on that local URL.

For password-reset delivery, configure `JOBSHIELD_SMTP_HOST`, `JOBSHIELD_SMTP_PORT`, `JOBSHIELD_SMTP_FROM`, `JOBSHIELD_SMTP_USER`, and `JOBSHIELD_SMTP_PASSWORD`. Without SMTP, set `JOBSHIELD_DEBUG_RESET_TOKEN=1` only for local development to return a reset token. Set `JOBSHIELD_SECRET_KEY` for deployments; `JOBSHIELD_HTTPS_ONLY=1` enables secure-only cookies when served behind HTTPS.

Generated reports are written under `reports/generated/`; model artifacts are written under `models/`. Training is explicit and is not triggered by API startup. The text experiment uses a stratified train/validation/test split, selects chi-square-ranked TF-IDF terms using the training partition only, chooses a feature budget on validation F1, and reports the final comparison on a held-out test partition. URL phishing is trained independently from URL-string features available without fetching a site; the dataset's page-content features are intentionally not used for raw-URL inference.

## Current scope and limitations

The current implementation includes SQLite-backed registration/login, PBKDF2 password hashes, signed sessions, normal-user/admin roles, password reset tokens, profile/password management, private analysis history and PDF reports, admin user/prediction/model/dataset/log APIs, and a responsive single-page UI for analysis/dashboard/history/profile/admin. A separate structured EMSCAD study now compares Logistic Regression, Random Forest and XGBoost with correlation pruning, chi-square, mutual information, L1, RFE, random-forest importance, permutation importance, SHAP and PCA. This remains a local research application, not a production-hardened service. Configure SMTP for usable emailed password resets, use HTTPS and a strong secret in deployment, and add rate limiting/operational monitoring before exposure. No labeled screenshot corpus or paired multimodal examples were supplied, so images/PDF scans use OCR-to-text and modality outputs remain independent; there is no learned fusion model or image classifier. BERT/DistilBERT was not run; URL phishing is independent and cannot establish recruitment fraud. The L1 structured selector did not converge in the recorded run and is marked tentative.

## Research integrity

Do not treat phishing labels as recruitment-fraud labels. Do not select features on the final test set. Do not report a gain unless generated experiment results support it. Any URL label mapping must be checked against the source documentation before deployment, and any fusion without paired labeled examples is rule-assisted/experimental, not supervised multimodal learning.
