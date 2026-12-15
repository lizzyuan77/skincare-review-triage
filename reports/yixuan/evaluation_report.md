# Evaluation on held-out products

We evaluated the final TF-IDF logistic regression and the negative-word dictionary on 4,567 reviews of 13 Clinique products. The final model was trained on 51 other products. A negative review had one or two stars, giving 399 negative reviews in the holdout (8.7%). [Final verification and split](../../output/04_verify_model/README.md)

## Contribution

- **Shared group work.** Stage 4 supplied the held-out predictions, dictionary baseline, and headline performance. This evaluation checks those results using the saved scores. [Stage 4 outputs](../../output/04_verify_model/README.md) · [Group modelling report](../../reports/liz/modelling_report.md)
- **This evaluation.** We completed the project guide's error audit by product category, skin-type mention, and free-sample mention. We added product-bootstrap intervals, a table of subgroup differences, and an exact breakdown of which ratings and products the model missed. We generated the tables and figures with the accompanying Python scripts. [Subgroup audit](../../output/evaluation/subgroup_audit.csv) · [Subgroup differences](../../output/evaluation/subgroup_gaps.csv) · [Run instructions](evaluation_README.md)

## Performance at the reply limit

At a 10% reply budget, both methods selected 457 reviews. The model caught **271 of the 399 negative reviews**, compared with **102** for the dictionary. This is 169 additional negative reviews at the same budget. The model's precision was 59.3%, meaning about six in ten selected reviews had one or two stars. [Capacity table](../../output/evaluation/capacity.csv)

| Method | Reviews selected | Negative reviews caught | Negative reviews missed | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF logistic regression | 457 | 271 | 128 | 67.9% | 59.3% |
| Negative-word dictionary | 457 | 102 | 297 | 25.6% | 22.3% |

For the model, raising the reply limit from 10% to 15% increased recall from 67.9% to 81.7% and decreased precision from 59.3% to 47.6%. The extra 228 replies caught 55 more negative reviews. Across all possible thresholds, the model reached a ROC AUC of 0.944 and average precision of 0.676. [Capacity table](../../output/evaluation/capacity.csv) · [Overall metrics](../../output/evaluation/metrics.csv)

![Recall and precision for both methods at review-selection limits from 5% to 30%.](../../output/evaluation/figures/capacity_tradeoff.png)

## Which reviews were missed?

The model selected 155 of 202 one-star reviews (76.7%) and 116 of 197 two-star reviews (58.9%). Among the 186 model-selected reviews with three to five stars, 95 had three stars. Several high-scoring three-star reviews contained clear complaints. For example, a review reported oily residue after using makeup remover. This illustrates the difference between the star-based outcome and which comments a customer-care team may want to read. [Rating breakdown](../../output/evaluation/errors_by_rating.csv) · [Stage 4 predictions](../../output/04_verify_model/test_predictions.csv)

![Selection rates at the 10% reply limit, shown for each star rating with counts.](../../output/evaluation/figures/selection_by_rating.png)

The model missed 37 of 85 negative reviews for the lid and lash makeup remover, the largest miss count for any individual product. It also missed 15 of 26 negative reviews for the Smart Clinical Repair Wrinkle Correcting Serum. These counts reflect a single reply budget across all products. [Product breakdown](../../output/evaluation/errors_by_product.csv)

## How well did the probabilities match observed rates?

Across the holdout, the mean predicted negative rate was 7.9%, compared with 8.7% observed. In the highest-risk tenth of reviews, the model predicted 54.9% negative, compared with 59.3% observed. For Moisture Surge Eye, the model predicted 24.7% negative across 65 reviews, compared with 46.2% observed. The model therefore ranked negatives well overall while underestimating risk for some groups. [Calibration table](../../output/evaluation/calibration.csv) · [Product breakdown](../../output/evaluation/errors_by_product.csv)

![Predicted and observed negative rates for ten groups ordered by model risk.](../../output/evaluation/figures/calibration.png)

## Subgroup error audit

We applied one 10% reply limit across all 4,567 holdout reviews. We joined the predictions to the cleaned data by product ID and review text. Product categories are the catalogue's top-level labels. The skin-type and free-sample groups use the project's keyword flags. They describe what the review text mentions. [Audit code](../../code/audit_holdout_subgroups.py)

| Group | Products | Reviews | Negatives caught / total | Recall | Selected reviews rated 3–5 stars | Predicted / observed negative rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Makeup | 3 | 2,335 | 127 / 197 | 64.5% | 41.7% | 7.3% / 8.4% |
| Men (product category) | 2 | 27 | 4 / 4 | 100.0% | 0.0% | 14.1% / 14.8% |
| Skincare | 8 | 2,205 | 140 / 198 | 70.7% | 40.4% | 8.5% / 9.0% |
| No skin-type mention | 13 | 3,005 | 166 / 248 | 66.9% | 43.7% | 7.7% / 8.3% |
| Skin-type mention | 13 | 1,562 | 105 / 151 | 69.5% | 35.2% | 8.2% / 9.7% |
| No free-sample mention | 13 | 3,626 | 247 / 351 | 70.4% | 39.6% | 8.8% / 9.7% |
| Free-sample mention | 12 | 941 | 24 / 48 | 50.0% | 50.0% | 4.5% / 5.1% |

Recall is the share of negative reviews selected. The 3–5-star column uses all selected reviews in each group as the denominator. Predicted and observed negative rates use all reviews in that group. Each dimension describes the same holdout from a different angle. [Subgroup table](../../output/evaluation/subgroup_audit.csv)

![Subgroup recall, share of selected reviews rated 3–5 stars, and calibration gaps with product-bootstrap intervals.](../../output/evaluation/figures/subgroup_audit.png)

### Gaps to follow up

| Comparison | Metric | Gap in percentage points | 95% product-bootstrap interval |
| --- | --- | ---: | ---: |
| Free-sample mention vs. no mention | Recall | −20.4 | [−34.6, +21.0] |
| Free-sample mention vs. no mention | Selected reviews rated 3–5 stars | +10.4 | [−18.2, +22.9] |
| Skin-type mention vs. no mention | Selected reviews rated 3–5 stars | −8.5 | [−20.5, +6.4] |
| Makeup vs. skincare | Recall | −6.2 | [−22.3, +12.0] |
| Men vs. skincare | Recall | +29.3 | [+23.0, +43.6] |
| Men vs. skincare | Selected reviews rated 3–5 stars | −40.4 | [−59.0, −16.9] |

The largest recall gap outside the smallest category was for free-sample mentions. The model caught only **24 of 48** negative reviews in that group. Its interval includes zero, so the gap is a useful target for further review, with substantial uncertainty about its size and direction. The Men category had only four negative reviews from two products. Its apparently strong results and intervals describe a very small product sample. Across all seven groups, average predicted and observed rates were within 1.5 percentage points. [Subgroup table](../../output/evaluation/subgroup_audit.csv) · [All comparisons](../../output/evaluation/subgroup_gaps.csv)

We flagged comparisons where the absolute gap exceeded five percentage points or the 95% interval excluded zero. The intervals come from 2,000 bootstrap draws of whole products. We reranked each draw at the same 10% reply limit, keeping the fitted model fixed. For a comparison, both groups used the same draw. These intervals are exploratory and reflect the variation across just 13 holdout products. [Audit code](../../code/audit_holdout_subgroups.py)

## Scope

The results describe Sephora reviews from one brand and 13 held-out products. Product-level estimates based on a small number of reviews can vary substantially. The measured outcome is whether the model prioritizes one- and two-star reviews when only the text is available.
