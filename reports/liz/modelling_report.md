# Modelling report: skincare review triage

Jiaqi (Liz) Yuan · December 13, 2026

## Summary

On 13 products no model saw during building, the chosen text model finds 67.9% of negative reviews when the care team answers only 10% of reviews. A hand-written negative-word dictionary finds 25.6%, and answering at random finds 10%.

- **Question:** which reviews should a customer-care team answer first, if it can answer only about 10%?
- **Final model:** TF-IDF of words and word pairs, fed to a logistic regression (C = 10). It reads the review text only, so it also works on messages that come without stars.
- **Held-out result:** AUC 0.944; 59.3% of the reviews it flags are truly negative; predicted risk matches the real rate (7.9% predicted vs 8.7% actual).
- **Interpretation:** a logit with named variables shows that return or refund talk, negative words, SPF products and risky ingredients go with negative reviews, while free-sample reviews and longer reviews are less negative.

## Data

The data are 24,340 Clinique reviews of 64 products from the Hugging Face dataset [soma-skincare-qa](https://huggingface.co/datasets/NeilFarmer/soma-skincare-qa), after removing 2,508 duplicates. Each review is joined on `product_id` to its product's details from the same dataset.

| Split | Products | Reviews | Negative | Used for |
| --- | --- | --- | --- | --- |
| Training (`final_test = 0`) | 51 | 19,773 | 11.2% | Building, tuning and choosing models |
| Held out (`final_test = 1`) | 13 | 4,567 | 8.7% | One final test (step 4) |

The 13 held-out products were drawn at random with a fixed seed: 3 makeup and 10 skincare, in proportion to the 14 and 50 in the data.

- **Outcome:** `neg` = 1 if the review gives 1 or 2 stars.
- **Text:** the review text, with 3,711 encoding errors repaired.
- **Text flags:** free sample, mentions of a reaction, price, return or skin type, and review length.
- **Product variables:** price, category, number of ingredients rated Moderate or High Risk, SPF, and the fragrance-free and oil-free tags.

## Method

Every model is scored with 5-fold cross-validation grouped by product, so a product's reviews are never in both the training and the scoring folds. This matches the real use: scoring reviews of products the model has not seen.

1. **Compare six models** (`03_compare_models.py`): base rate; dictionary count; dictionary plus text flags; dictionary plus flags and product variables; TF-IDF text; TF-IDF plus flags and product variables.
2. **Tune the text model** (`03b_tune_text_models.py`): 81 settings across word length (1 to 3 words), minimum word frequency (2, 5, 10), regularization strength (C = 0.3 to 10), class weighting, and Naive Bayes.
3. **Explain with a logit** (`03c_logit_explain.py`): a logistic regression on named variables, with standard errors clustered by product.
4. **Verify once** (`04_verify_model.py`): fit the chosen model on all 51 training products and score the 13 held-out products.

The main score is **recall at 10% capacity**: the share of all negative reviews found if the team answers the 10% the model rates riskiest. AUC (ranking quality) and log loss (quality of the probabilities, lower is better) are reported too.

## Why the test holds out whole products

We split by product, not by randomly drawn reviews, because a random split lets the model peek at the products it is tested on. The two splits answer different questions:

| Split | Question it answers |
| --- | --- |
| Random reviews within each product | How well does the model score new reviews of products it already knows? |
| Whole products held out (used here) | How well does it score reviews of products it has never seen? |

- **Leakage:** reviews of one product share very specific words, such as its name, its shades ("black honey") and its typical complaint ("oxidized", "smudges"). With a random split the model has already learned these when it meets the test reviews, so its score is too optimistic.
- **Real use:** Clinique keeps launching products, and the care team must triage complaints about them from the first day. Holding out whole products tests exactly that.

The data show the leakage. Every model scores higher with a random split, and the gap is largest when product variables are added:

| Model (AUC) | Whole products held out | Random reviews | Gap |
| --- | --- | --- | --- |
| TF-IDF | 0.939 | 0.948 | 0.009 |
| TF-IDF + flags + product variables | 0.915 | 0.940 | 0.025 |
| Dictionary + flags + product variables | 0.725 | 0.747 | 0.022 |

With a random split, product variables seem to help TF-IDF. With whole products held out they hurt, because the model had partly memorized which products are bad. The text model alone loses little (61.5% of negative reviews found at 10% on unseen products, 63.6% on known ones), so it does not depend on memorizing products.

## Model comparison and tuning

The text model beats every model built on named variables by a wide margin; tuning adds about 2 points.

| Model (grouped CV, 51 products) | AUC | Recall at 10% | Log loss |
| --- | --- | --- | --- |
| Base rate | 0.422 | 7.9% | 0.354 |
| Dictionary count | 0.674 | 27.7% | 0.322 |
| Dictionary + text flags | 0.711 | 34.3% | 0.308 |
| Dictionary + flags + product variables | 0.725 | 32.7% | 0.310 |
| TF-IDF + flags + product variables | 0.915 | 57.9% | 0.211 |
| TF-IDF (word pairs, min\_df 5, C = 1) | 0.939 | 61.5% | 0.212 |
| **TF-IDF tuned (C = 10): chosen** | **0.941** | **63.1%** | **0.180** |

- **Adding product variables to TF-IDF hurts** (61.5% to 57.9%): with only 51 products, they let the model learn product-specific patterns that do not carry to new products.
- **Tuning:** the best of 81 settings (1-3 word phrases, min\_df 2, C = 10) reached 63.3%. The top settings sit within about 1 point of each other, which is about 22 negative reviews, so the simpler word-pair model was kept.
- **Less regularization gives better probabilities:** C = 10 cuts log loss from 0.212 to 0.180.
- **Naive Bayes** reached 60.7% at best.

## What goes with a negative review

Return talk and negative words are the strongest signals; among product features, only SPF is clearly significant. The table shows the logit with all variables (19,773 reviews, standard errors clustered by 51 products). Effects are average changes in the chance a review is negative, in percentage points.

| Variable | Effect (points) | Odds ratio | p-value |
| --- | --- | --- | --- |
| Mentions a return or refund | +16.6 | 7.05 | < 0.001 |
| Each extra dictionary word | +6.9 | 2.27 | < 0.001 |
| SPF product | +4.3 | 1.65 | 0.016 |
| Log price | +3.3 | 1.47 | 0.19 |
| Each risky ingredient | +2.1 | 1.28 | 0.06 |
| Mentions price | +1.5 | 1.20 | 0.28 |
| Mentions skin type | -0.1 | 0.99 | 0.94 |
| Mentions a reaction | -1.6 | 0.83 | 0.06 |
| Fragrance-free tag | -2.1 | 0.78 | 0.26 |
| Makeup (vs skincare) | -2.6 | 0.74 | 0.22 |
| Oil-free tag | -3.8 | 0.64 | 0.12 |
| Free-sample review | -4.6 | 0.58 | 0.005 |
| Log review length | -5.6 | 0.52 | < 0.001 |

- **Fit:** pseudo R² is 0.131 with text variables only and 0.146 with product variables added. Named variables explain why reviews turn negative, but they predict far worse than the words themselves (AUC 0.73 vs 0.94).
- **Free samples:** reviewers who got the product free are less likely to be negative, a known positivity bias in sponsored reviews.
- **Reaction flag:** its sign is negative because the dictionary already counts most reaction words, and phrases such as "no redness" also trigger the flag.

## Verification on 13 held-out products

The chosen model does as well on unseen products as in cross-validation: AUC 0.944, and 67.9% of negative reviews found at 10% capacity (63.1% in cross-validation).

| Held-out products (4,567 reviews) | AUC | Found at 10% | Precision at 10% | Log loss |
| --- | --- | --- | --- | --- |
| TF-IDF model | 0.944 | 67.9% | 59.3% | 0.154 |
| Negative-word dictionary | 0.629 | 25.6% | 22.3% |  |

![Capture curve on the 13 held-out products](figures/capture_curve.png)

*Source: `output/04_verify_model/capture_curve.csv`, 13 held-out products, 4,567 reviews.*

The model's curve rises steeply: answering one review in five already reaches almost nine in ten negative reviews.

![Calibration on the 13 held-out products](figures/calibration.png)

*Source: `output/04_verify_model/calibration.csv`, 13 held-out products, 4,567 reviews; break-even from $6 reply, $2 follow-up, $50 customer value.*

The probabilities can be trusted for the decision analysis: on average the model predicts 7.9% negative against 8.7% actual, and only the two riskiest groups sit above the 15% break-even where a reply pays for itself.

- **Weak spot:** the model under-predicts products with many complaints, such as Moisture Surge Eye (24.7% predicted, 46.2% actual), because it reads each review alone and knows nothing about the product.
- **Missed reviews** are mostly mild 2-star reviews that praise the product first ("It takes off makeup good enough, but..."). **False alarms** are mostly 3-star reviews written in negative language, which a care team would likely want to answer anyway.

## Limitations and next steps

- **One brand:** all reviews are Clinique, so results may not carry to other brands; brand cannot be a variable.
- **Product variables rest on 51 products:** their effects are imprecise, and the logit is descriptive, not causal.
- **Measuring, not forecasting:** the stars and the text are written together, so the model reads dissatisfaction from the text rather than predicting it in advance. That is the intended use: scoring messages that come without stars.
- **Next:** decision analysis with the cost and value figures ($6 per reply, $2 follow-up, $50 customer value), and adding a product-level signal to fix under-prediction for products with many complaints.

**Files** (repository `skincare-review-triage`): `code/03_compare_models.py`, `03b_tune_text_models.py`, `03c_logit_explain.py`, `04_verify_model.py`; results in `output/03_compare_models/` and `output/04_verify_model/`.
