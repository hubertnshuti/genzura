# Genzura: The Project Explained

This document explains every step in plain language: what was done, and why.

## 1. The problem
Scammers send links that copy banks, MTN MoMo, Irembo and job offers. One click can lead someone to type a PIN or password into a fake page.
The goal: **given only a link, predict whether it is malicious**, fast, and without opening the page.

Why not open the page? Opening a scam page is risky (it can attack the server), slow, and can expose the user's data.
Reading only the link text is safe and takes about 12 milliseconds.

## 2. Data
- **Training data:** 1,121,976 URLs from two large public datasets: PhiUSIIL (UCI, 2024) and Mixed-886K (Hugging Face).
- **Label rule used everywhere:** 1 = malicious, 0 = safe. PhiUSIIL uses the opposite (1 = legitimate), so it was flipped.
- **Three extra test sets, never used for training:** Hannousse 2021 (a different research dataset), fresh phishing links downloaded on 17 Dec 2026 together with popular legitimate sites (Tranco list), and a Rwanda set of 70 links.

## 3. An important discovery: the "shortcut" problem
Many research papers report 99% accuracy on phishing datasets. When the data was explored, a shortcut appeared:
in PhiUSIIL, **0% of safe URLs have a path** (they are all homepages like `www.site.com`), while **28% of phishing URLs do**.
A model trained only on this data learns "a link with a path is phishing", which is wrong in real life
(`irembo.gov.rw/home/citizen/all_services` is safe).

What was done about it:
1. **Merged a second large dataset** where 69% of safe URLs have paths, so "has a path" no longer predicts the answer.
2. **Normalized every URL** the same way (removed `https://`, `www.` and trailing `/`), so the model cannot learn which dataset a link came from by its format.
3. **Split by website**, not by row (see step 5).
4. **Tested on data from completely different sources.**

This is why the results are around 91%, not 99%. They are honest numbers that hold on new data.

## 4. Cleaning
- Removed empty or broken rows.
- Removed duplicate URLs after normalization.
- Removed 143 URLs that appeared with both labels (we can't know which label is right).
- Removed from the external test sets any URL that was already in the training data (2,699 from Hannousse, 1,602 from the fresh set), so those tests stay fair.

Result: **1,017,407 clean URLs** (329,309 malicious, 688,098 safe).

## 5. Splitting: train / validation / test
- **80% train** (838,470): the model learns from these.
- **10% validation** (94,665): used to compare models and choose thresholds.
- **10% test** (84,272): used only once, at the very end.

The split is **by website (registered domain)**. All links from `bk-verify.com` go to the same side.
Otherwise the model could memorize a scam site's name from training and "recognize" it in the test, which would inflate the score.

## 6. Turning a link into numbers (features)
A model only understands numbers. Two methods were used:

**A. 34 hand-made features.** Things a security expert would check, such as:
- Brand name on the wrong website (`bk` in `bk-rwanda-verify.com`, but the real BK site is `bk.rw`)
- Misspelled brand (`irernbo` vs `irembo`), checked using edit distance
- Suspicious ending (`.xyz`, `.top`, `.online`), raw IP address, `@` trick, look-alike letters (punycode)
- Bait words (`login`, `verify`, `claim`, `bonus`, `otp`)
- Free hosting often abused (`firebaseapp.com`, `vercel.app`, `000webhostapp.com`)
- Length, dashes, digits, number of sub-parts, randomness of the name (entropy)

**B. Character n-grams.** The link is cut into all 3-, 4- and 5-letter pieces (`ver`, `veri`, `verif`...).
The model learns by itself which pieces are typical of scams. TF-IDF gives less weight to pieces that appear everywhere (like `.com`).

## 7. Choosing the algorithm
11 approaches were trained on the same 200,000 URLs and scored on validation plus two external sets:

| Approach | Validation F1 | Other dataset F1 | Fresh links F1 |
|---|---:|---:|---:|
| Rules only (no ML), the baseline | 0.42 | 0.49 | 0.66 |
| Logistic Regression [A] | 0.71 | 0.71 | 0.83 |
| Naive Bayes [A] | 0.62 | 0.67 | 0.81 |
| Decision Tree [A] | 0.73 | 0.76 | 0.85 |
| Random Forest [A] | 0.81 | 0.82 | 0.89 |
| LightGBM [A] | 0.83 | 0.83 | 0.89 |
| Neural Network (MLP) [A] | 0.82 | 0.82 | 0.88 |
| Naive Bayes [B] | 0.85 | 0.85 | 0.80 |
| Logistic Regression [B] | 0.88 | 0.88 | 0.84 |
| Linear SVM [B] | 0.88 | 0.88 | 0.85 |
| **LightGBM + n-gram score [A + B]** | **0.90** | **0.90** | **0.90** |

What this shows:
- ML clearly beats hand-written rules (0.42 → 0.90).
- A single tree overfits. Many trees (Random Forest, LightGBM) do better.
- N-gram models are strong on similar data but weaker on fresh links. Hand-made features are the opposite.
- **Combining both** gets the best of each, and it was the best on all three sets, so it was chosen.

How the combined model works:
1. Logistic Regression reads the n-grams and gives a text score.
2. LightGBM uses the 34 features + that text score to give the final probability.

To avoid cheating, the text score used to train LightGBM was produced on links the text model had not seen ("out-of-fold" predictions).

## 8. Final training and thresholds
The chosen model was retrained on the full 838,470 training URLs. The model outputs a probability, and three cut-off points were chosen on the validation set:
- **Decision (0.53):** best balance of precision and recall (best F1). Used for the reported results.
- **Dangerous (≥ 0.77):** only about 1% of safe links score this high.
- **Suspicious (≥ 0.12):** catches 95% of scams.

So: below 0.12 = SAFE, 0.12–0.77 = SUSPICIOUS, 0.77 and above = DANGEROUS.

## 9. Results
| Test set | Recall | Precision | False positive rate | F1 |
|---|---:|---:|---:|---:|
| Test (unseen websites, 84,272) | 0.870 | 0.954 | 0.022 | 0.910 |
| Hannousse 2021 (8,373) | 0.920 | 0.902 | 0.054 | 0.911 |
| Fresh Dec 2026 (8,514) | 0.913 | 0.906 | 0.137 | 0.909 |
| Rwanda (70) | 1.000 | 0.833 | 0.150 | 0.909 |

What the metrics mean:
- **Recall:** of all real scams, how many were caught. 0.87 means 87 of 100.
- **Precision:** when the model says "scam", how often it is right.
- **False positive rate (FPR):** of all safe links, how many were wrongly flagged.
- **F1:** a single score balancing precision and recall.
- **ROC-AUC (0.976 on test):** how well the model ranks scams above safe links. 1.0 is perfect, 0.5 is guessing.

Why accuracy isn't the main number: if 68% of links are safe, a model that always says "safe" gets 68% accuracy while catching zero scams.

On Rwanda: the model caught **all 30 scam links**. Some real Rwandan sites were flagged (for example `bk.rw/personal/accounts`), because the word "accounts" and very short domain names look like scam patterns in the training data.
This is solved in practice by the **allowlist layer**: official sites (bk.rw, mtn.co.rw...) and any `.gov.rw` / `.ac.rw` site are trusted directly. Only Rwandan institutions can register those endings. With it, 36 of the 40 real sites are SAFE.

## 10. Explaining each decision
For every link, LightGBM can show how much each feature pushed the score up or down (SHAP values).
The top reasons are translated into plain sentences, for example "uses a brand name but is not that brand's real website".

## 11. Limitations and next steps
- More false alarms on short homepages of popular sites. Fix: larger allowlist and more Rwandan safe links in training.
- Shortened links (bit.ly) must be expanded by the app first.
- Next: read the message text too (for example "I sent you money by mistake"), in Kinyarwanda and English.
- Then: the WhatsApp bot, web page, Chrome extension and Android app, all calling this model.

## 12. Questions you may be asked
- **Why not 99% like papers?** Because those results often come from shortcuts and random splits. We split by website and tested on other sources. Our 91% holds on new data.
- **Why LightGBM?** It was best on every test set, is fast (12 ms), small (11 MB) and can explain its decisions.
- **Is it overfitting?** Validation (0.915), test (0.910) and external sets (0.909–0.911) give almost the same F1, so it generalizes.
- **Why not deep learning?** The neural network (MLP) was tested and was not better than LightGBM, while being slower and harder to explain.
- **Can scammers fool it?** Some can, so it is one layer among others: allowlist, blocklists, user reports and regular retraining on new scam links.
