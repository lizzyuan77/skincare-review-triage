# 6. Product-level signal

Written by `code/06_product_signal.py`. The review model reads each review alone, so it under-predicts products that draw many complaints. A second-stage logit adds a product signal on top of the review score, fitted on the 51 training products and scored once on the 13 held-out products.

- **Product mood** (leak-free): average text log-odds score of the product's *other* reviews. It uses text only, no star ratings, so it is available for a new product once it has a few reviews.
- **Catalogue rating**: the product's average stars on Sephora. It is computed from the same reviews' stars, so it leaks the outcome; shown only for comparison.

| Held-out (13 products) | AUC | Found at 10% | Log loss | Product calibration error |
| --- | --- | --- | --- | --- |
| Review text only | 0.944 | 67.9% | 0.153 | 1.6 points |
| + product mood | 0.946 | 67.4% | 0.150 | 0.9 points |
| + catalogue rating (leaks) | 0.946 | 67.9% | 0.150 | 0.9 points |

Product calibration error = review-weighted average gap between a product's predicted and actual negative share. Product mood reduces it by about **45%** without using any star ratings, and does as well as the leaky catalogue rating; ranking (AUC, recall) barely changes. The complaint-heavy Moisture Surge Eye concentrate moves from 28% to 36% predicted (46% actual). Use it when the predicted probabilities drive decisions (reply thresholds), not for ranking.

Files: `results.csv`, `by_product.csv`, `stage2_coefficients.csv`, `figure_product_calibration.png`.

## Interpretation limits

- The text-only reference here is a second-stage recalibration of the original score; it is not the raw saved-model probability. This explains why the eye concentrate reference is 28% here versus about 25% in stage 4.
- Product mood uses other reviews in the evaluation batch. It contains no target stars, but it assumes those other reviews are available at scoring time. Without timestamps this is not a validated real-time cold-start policy.
- Catalogue stars are outcome-derived and potentially overlapping with review labels. Keep them as a leakage-prone diagnostic, not an approved deployable predictor; the exact overlap cannot be established from these files.
- The holdout had already been inspected before this extension. Treat the improvement as exploratory. The saved final model remains unchanged.
