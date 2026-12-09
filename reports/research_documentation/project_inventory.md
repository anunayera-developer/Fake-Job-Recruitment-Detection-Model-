# Project Inventory and Initial Dataset Audit

## Existing workspace

| Resource | Size | Description | Action |
| --- | ---: | --- | --- |
| `fake_job_postings.csv` | 50,059,969 bytes | EMSCAD-style job postings dataset | Preserved in place |
| `PhiUSIIL_Phishing_URL_Dataset.csv` | 56,854,345 bytes | URL phishing dataset | Preserved in place |

No notebooks, source scripts, serialized models, documentation, image/PDF datasets, or research papers were present when inspected. The requested base paper, *AI-Powered Fake Job Detection Using Multimodal Hybrid Intelligence*, therefore cannot be reproduced or assessed from this workspace alone.

## Dataset summary

| Dataset | Rows | Columns | Target | Class counts | Missing values | Duplicate rows |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| EMSCAD job postings | 17,880 | 18 | `fraudulent` | 0: 17,014; 1: 866 | 70,106 cells | 0 |
| PhiUSIIL URL | 235,795 | 56 | `label` | 0: 100,945; 1: 134,850 | 0 cells | 0 |

EMSCAD fields include title, location, department, salary range, company profile, description, requirements, benefits, telecommuting, company-logo/question flags, employment type, experience, education, industry, function, and fraud label. Fraud prevalence is 4.84%, so accuracy alone is not an adequate metric. Missing values are frequent in optional profile/job fields; text inputs should be filled with empty strings and structured missingness can be retained as an explicit category.

The URL dataset includes raw URL/domain/TLD fields, URL structure and character statistics, HTTPS/IP flags, and many page-content indicators (title, description, forms, images, scripts, references). The latter require retrieving or crawling a page and cannot be computed from an arbitrary raw URL alone. They are excluded from the raw-URL model. The observed class examples indicate label 0 is phishing and label 1 is legitimate, but the original dataset label key was not present and this mapping remains an assumption until verified against the official source.

## Suitability and limitations

- Job text and structured job fields can train a recruitment-fraud classifier directly.
- Raw URL and URL-structural fields can train a separate phishing classifier. It is not a job-fraud classifier.
- OCR can turn supplied images into text for the text model. No screenshot labels were supplied, so no image classifier can be trained or evaluated.
- PDF text can be extracted and passed through the text model; scanned PDFs require an installed OCR engine.
- No paired job/text/URL/image examples were supplied, so supervised multimodal fusion cannot be validated. Any fusion score is experimental and must expose missing/unavailable modalities.

## Reproducible report

Run `python scripts/inspect_datasets.py` to generate machine-readable schema, missingness, duplicate, class, numeric-correlation, data-quality, and suitability reports from the actual files. Generated tables and plots are kept separate from source datasets.
