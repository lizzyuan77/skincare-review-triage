# 4. Verify the chosen model

Written by `code/04_verify_model.py`. The chosen model (TF-IDF words + word pairs, min_df 5, logistic regression C = 10) is fitted on the 51 training products and scored once on the 13 held-out products (`final_test == 1`: 4,567 reviews, 8.7% negative), which no model saw during building or tuning.

- `test_results.csv`: AUC, recall and precision at 10% capacity, log loss, Brier score
- `capture_curve.csv`: share of negative reviews found at 5-30% capacity
- `calibration.csv`: predicted vs actual negative share by decile
- `test_by_product.csv`: actual vs predicted negative share for each held-out product
- `test_predictions.csv`: every held-out review with its predicted probability and whether it would be answered at 10%
- `run_log.txt`: everything the script prints, including missed reviews and false alarms

Main numbers: TF-IDF AUC 0.944, answering the top 10% finds 67.9% of negative reviews (precision 59.3%); the dictionary finds 25.6% (AUC 0.629). Calibration is good: mean predicted 7.9% vs actual 8.7%; top decile 54.9% predicted vs 59.3% actual. The model under-predicts products with many complaints (e.g. Moisture Surge Eye: 24.7% predicted vs 46.2% actual).
