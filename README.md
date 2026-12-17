# Genzura: Scam Link Detection Model

Genzura checks a web link and says whether it is a scam (phishing) **without opening the page**.
It gives a risk score from 0 to 100, a verdict (SAFE / SUSPICIOUS / DANGEROUS) and the reasons.

Built for the module **CE80561 Computing Intelligence and Applications**, University of Rwanda, College of Science and Technology.
Author: Hubert Nshuti Ngendahayo.

```text
$ python -m genzura.predict "https://bk-rwanda-verify.com/login"
{'risk_score': 100, 'verdict': 'DANGEROUS', 'reasons': ['letter patterns in the link resemble known scam links',
 'website name has many dashes (e.g. bk-rwanda-verify)', 'website name looks random or machine-generated']}
```

## Why
Rwandan banks (BNR, Bank of Kigali, Equity, BPR) issued alerts in 2026 about fake links that steal account details,
and a BNR survey (Oct 2025) found 84% of digital financial service users had received scam messages in the past year.
People are told "don't click unknown links", but they cannot tell which links are fake. Genzura makes that decision for them.

## Results (final model)

| Test set | What it is | URLs | Scams caught (recall) | Precision | Safe links flagged (FPR) | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Test (unseen websites) | 10% of data, no website shared with training | 84,272 | 0.870 | 0.954 | 0.022 | **0.910** | 0.976 |
| Hannousse 2021 | different dataset, never used in training | 8,373 | 0.920 | 0.902 | 0.054 | **0.911** | 0.979 |
| Fresh Dec 2026 | live phishing feeds collected on 17 Dec 2026 + top websites | 8,514 | 0.913 | 0.906 | 0.137 | **0.909** | 0.953 |
| Rwanda | 40 real Rwandan sites + 30 Rwanda-style scam links | 70 | 1.000 (30/30) | 0.833 | 0.150 | **0.909** | 0.984 |

With the allowlist layer (official sites like bk.rw and any `.gov.rw` / `.ac.rw` domain), 36 of the 40 real Rwandan sites are marked SAFE.
Model size: 11 MB. Speed: about 12 ms per link on a normal CPU.

![Results](reports/figures/final_results_by_set.png)

## How the algorithm was chosen
11 approaches were trained on the same 200,000 URLs and scored on 3 different test sets ([full table](reports/model_comparison.csv)).

![Comparison](reports/figures/model_comparison.png)

The winner, **LightGBM + n-gram score**, is best on all three sets. It works in two stages:
1. **Logistic Regression on character n-grams** (3-5 letter pieces like `veri`, `-secur`) gives a "text score".
2. **LightGBM** (gradient-boosted decision trees) combines that score with **34 hand-made features**
   (brand name on the wrong website, misspelled brand, suspicious ending like `.xyz`, raw IP address, bait words, free hosting...).

## Data
| Source | Used for | Size after cleaning |
|---|---|---:|
| PhiUSIIL (UCI, 2024) + Mixed-886K (Hugging Face) | training / validation / test | 1,017,407 URLs (329,309 malicious) |
| Hannousse et al. 2021 | independent test | 8,373 |
| phishunt.io, OpenPhish, Phishing.Database (17 Dec 2026) + Tranco top sites | fresh test | 8,514 |
| Hand-made Rwanda set ([file](data/rwanda_test_set.csv)) | Rwanda test | 70 |

Scam examples in the Rwanda set are **synthetic** (written to copy patterns from public bank and RIB warnings), and were never visited.

## Run it yourself
```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m genzura.download_data     # 0. download raw data (~200 MB)
python -m genzura.build_dataset     # 1. clean, merge, compute features (~2 min)
python -m genzura.compare_models    # 2. compare 11 approaches (~5 min)
python -m genzura.train_final       # 3. train final model, pick thresholds, test (~7 min)
python -m genzura.make_figures      # 4. charts and tables
python -m pytest tests -q           # unit tests
python -m genzura.predict "https://example.com/login"
```

## Project structure
```
src/genzura/   normalize.py, features.py, build_dataset.py, compare_models.py, train_final.py, predict.py
models/        genzura_model.joblib (final model)
reports/       results (JSON/CSV) and figures
docs/          PROJECT_EXPLAINED.md - every step in plain English
tests/         unit tests
```

## Limitations
- Safe-link false alarms are higher on short top-website homepages (13.7%) and on some Rwandan sites without the allowlist. The allowlist layer handles known official sites.
- Shortened links (bit.ly) must be expanded by the app before scoring.
- The model only reads the link. It does not read the message text yet (planned next).

See [docs/PROJECT_EXPLAINED.md](docs/PROJECT_EXPLAINED.md) for the full explanation.
