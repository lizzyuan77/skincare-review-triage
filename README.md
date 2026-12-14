# Skincare review triage

AEDS 6300 Econometrics I (Penn, Fall 2026), Group 9: Ben Bewick, Hanfei She, Yixuan Wang, Jiaqi (Liz) Yuan.

**Question.** A customer-care team can reply personally to only about 10% of product reviews. Which reviews should it answer first? We predict whether a review is negative (1 or 2 stars) from its text alone, so the same model can score messages that come without a star rating (emails, social media comments).

**Data.** 24,340 Clinique reviews of 64 products from the Hugging Face dataset [`soma-skincare-qa`](https://huggingface.co/datasets/NeilFarmer/soma-skincare-qa), merged with each product's price and category. The dataset has no stated license; it is copied here for coursework only, with credit to the source.

## Project stages

Each stage has one script in `code/` and one folder in `output/` with the same number. Every output folder has a README that lists its files and the main numbers.

| # | Stage | Script | Results in | Status |
| --- | --- | --- | --- | --- |
| 1 | Clean the data | [`01_clean_data.py`](code/01_clean_data.py) | [`data/clean/`](data/clean) | Done |
| 2 | Exploratory data analysis | [`02_eda.py`](code/02_eda.py) | [`output/02_eda/`](output/02_eda) | Done |
| 3 | Build and compare models (dictionary vs TF-IDF, grouped cross-validation) | [`03_compare_models.py`](code/03_compare_models.py) | [`output/03_compare_models/`](output/03_compare_models) | First round done |
| 4 | Verify the chosen model on held-out products, check calibration | [`04_verify_model.py`](code/04_verify_model.py) | [`output/04_verify_model/`](output/04_verify_model) | Done |
| 5 | Further analysis (skincare vs makeup, decision analysis) | [`05_product_types.py`](code/05_product_types.py) | [`output/05_further_analysis/`](output/05_further_analysis) | Product types done |
| 6 | Conclusions and presentation | | [`slides/`](slides), [`reports/`](reports) | To do |

## Results so far

- 10.7% of reviews are negative.
- In cross-validation grouped by product, a TF-IDF logistic regression reaches AUC 0.94; a hand-written negative-word dictionary reaches 0.67.
- If the team answers the 10% of reviews the model rates riskiest, it reaches 63% of all negative reviews; ranking by the dictionary reaches 29%.
- The model ranks reviews well, but its probabilities are too cautious: the riskiest tenth of reviews is predicted 47% negative and is actually 67% negative. Stage 4 will check this on held-out products.
- Makeup ratings are more spread out than skincare ratings, and the complaints differ: skincare complaints are about reactions (breakouts, rashes), makeup complaints about shade and wear.

## How to run

The scripts form one pipeline: each step reads only what the steps before it wrote. Run everything in order with

```
pip install -r requirements.txt
python code/run_all.py        # about 1 minute; run from this top folder
```

| Step | Script | Reads | Writes |
| --- | --- | --- | --- |
| 1 | `code/01_clean_data.py` | `data/raw/train.parquet`, `test.parquet` | `data/clean/reviews_clean.parquet`, `products.csv`, `ingredients.csv`, `train_test_split.csv` |
| 2 | `code/02_eda.py` | `data/clean/reviews_clean.parquet` | `output/02_eda/` |
| 3 | `code/03_compare_models.py` | clean reviews, training products only | `output/03_compare_models/model_comparison.csv`, `capture_curve.csv`, `calibration.csv`, `top_words.csv`, `review_predictions.csv`, `run_log.txt` |
| 3b | `code/03b_tune_text_models.py` | clean reviews, training products only | `output/03_compare_models/tuning_grid.csv` |
| 3c | `code/03c_logit_explain.py` | clean reviews, training products only | `output/03_compare_models/logit_results.csv`, `logit_summary.txt` |
| 4 | `code/04_verify_model.py` | clean reviews, all products | `models/final_tfidf_logit.joblib`, `output/04_verify_model/` |
| 5 | `code/05_product_types.py` | clean reviews | `output/05_further_analysis/` |

`code/EDA v1.1.R` (Ben) is an R version of the exploration; it reads `data/clean/` too.

## Train/test split

The split is fixed in the clean data: column `final_test` in `data/clean/reviews_clean.parquet` (1 = one of the 13 held-out products, 0 = one of the 51 training products). `data/clean/train_test_split.csv` lists the 64 products and their split. Use `final_test`, not `hf_split`: 56 of the 64 products appear in both halves of the Hugging Face split.

## Reproducibility and the saved model

Results are the same on every run. Fitting is deterministic (scikit-learn logistic regression with the `liblinear` solver; `GroupKFold` does not shuffle). The only random draws use fixed seeds: the train/test split (seed 2026, `01_clean_data.py`), the tie-break when ranking by the dictionary (seed 0), and the random-split comparison (seed 42).

The final model is saved in `models/final_tfidf_logit.joblib`: the fitted TF-IDF vectorizer and logistic regression, trained on the 51 training products (scikit-learn 1.7.2; load it with the same version). To score reviews without retraining:

```python
import joblib, pandas as pd
b = joblib.load('models/final_tfidf_logit.joblib')
r = pd.read_parquet('data/clean/reviews_clean.parquet')
test = r[r.final_test == 1]
p = b['model'].predict_proba(b['vectorizer'].transform(test.text))[:, 1]   # probability each review is negative
```

## Folders

```
data/raw/         the two Hugging Face files (never edit)
data/clean/       built by 01_clean_data.py
code/             one script per stage
output/NN_stage/  tables and figures written by script NN
models/           the saved final model (written by 04_verify_model.py)
slides/           the 5-slide presentation (Dec 15)
reports/<name>/   each member's individual report
```

## Rules for the group

1. Never edit data or output files by hand; change the code and re-run it.
2. Changes to `code/` go through a pull request that another member reviews.
3. When you finish a stage, write its main numbers in that stage's `output/` README so everyone can use them in their report.
4. Write only in your own `reports/` folder.
