# 3. Build and compare models

Written by `code/03_compare_models.py`.

- `model_comparison.csv`: AUC, log loss, Brier score, and precision/recall when answering the top 10%, for 6 models under grouped and random cross-validation
- `capture_curve.csv`: share of negative reviews found when answering the top 5-30%
- `calibration.csv`: predicted vs actual negative share by decile of predicted risk, for the chosen model (model 5, TF-IDF)
- `top_words.csv`: words and word pairs that push a review toward negative or positive
- `review_predictions.csv`: every review with `p_hat`, the chosen model's predicted probability that it is negative (predicted by a model that never saw that review's product)
- `run_log.txt`: everything the script prints

Main numbers (grouped by product): TF-IDF AUC 0.942, answering the top 10% finds 62.8% of negative reviews; dictionary AUC 0.673, finds 27.8% (28.9% as a pure ranking rule). Adding price, category and hand-made flags to TF-IDF lowers AUC to 0.877, so the chosen model is TF-IDF alone (model 5).

Calibration: the ranking is good but the probabilities are too cautious at both ends. The riskiest tenth of reviews has a predicted negative share of 47% and an actual share of 67%; the safest three tenths are predicted at 1-3% and are almost never negative.


## Update: training products only, tuning and interpretable logit

All step 3 scripts now use only the 51 training products (`final_test == 0`, 19,773 reviews, 11.2% negative).

**`03_compare_models.py`** (grouped CV): TF-IDF AUC 0.939, finds 61.5% of negative reviews at 10% capacity; dictionary 0.674 / 27.7%; dictionary + flags + product 0.725 / 32.7%.

**`03b_tune_text_models.py`** -> `tuning_grid.csv`: 9 TF-IDF settings x 9 classifiers. Best recall at 10% is 63.3% (1-3 grams, min_df 2, logit C=10); the top settings are all within about 1 point of each other (1 point = about 22 negative reviews). A larger C (less shrinkage) gives clearly better probabilities (log loss 0.18 vs 0.21). Naive Bayes is a little worse (60.7%). Proposed final model: 1-2 grams, min_df 5, logit C=10 (recall 63.1%, AUC 0.941, log loss 0.180): as good as the best and simpler.

**`03c_logit_explain.py`** -> `logit_results.csv`, `logit_summary.txt`: logit of `neg` on named variables, standard errors clustered by product. Holding the rest fixed (average marginal effects):
- each extra dictionary word: +6.9 points; mentioning a return or refund: +16.6 points
- free-sample reviews: -4.6 points (p = 0.005)
- 10% longer review: about -0.5 points (log length, p < 0.001)
- SPF products: +4.3 points (p = 0.016); each risky ingredient +2.1 points (p = 0.06); price, makeup, fragrance-free and oil-free not significant
- `mentions_reaction` comes out negative because the dictionary already counts most reaction words, and phrases like "no redness" also match the flag
- pseudo R2: 0.131 text variables only, 0.146 with product variables
