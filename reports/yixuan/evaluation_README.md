# Holdout evaluation

This guide accompanies the complete evaluation of the final TF-IDF logistic regression on 4,567 reviews from 13 held-out Clinique products. It checks the group's headline comparison with the negative-word dictionary and adds the subgroup error audit specified in the [project guide](../../docs/Group%209%20Project%20Guide.docx). Start with the [evaluation report](evaluation_report.md#contribution).

## Run from the repository root

1. Use a checkout that contains the evaluation files, the stage 4 predictions, and the cleaned data.
2. Install the project dependencies if you have not installed them yet.
3. Run the scripts from the repository root.

```bash
python -m pip install -r requirements.txt
python code/evaluate_holdout.py
python code/plot_holdout_evaluation.py
python code/audit_holdout_subgroups.py
```

The first script reads [`test_predictions.csv`](../../output/04_verify_model/test_predictions.csv) and writes the overall evaluation tables in `output/evaluation/`. The second turns those tables into figures. The subgroup script joins the saved predictions to [`reviews_clean.parquet`](../../data/clean/reviews_clean.parquet) and writes the subgroup tables and figure. The scripts use the existing fitted model's saved scores.

The shipped results use `main` commit `1ae2c9483ed2cc7510326064ee8df2bbf9a27b2f`. The prediction file's Git blob ID is `af91ad1c8e48527b5d5a2f219a715d2b1cd8034b`. The cleaned data blob ID is `2084944c41be11011a06ecc33102f40f1c9a86e2`. Keep predictions in their original row order so the dictionary baseline uses the same seeded tie-break as stage 4. The subgroup audit checks that the join matches every holdout review and that the saved reply flags agree with the top 10% of the risk ranking.

## Files

| File | What it shows |
| --- | --- |
| [`metrics.csv`](../../output/evaluation/metrics.csv) | ROC AUC and average precision for both methods, plus log loss and Brier score for the probability model |
| [`capacity.csv`](../../output/evaluation/capacity.csv) | Reviews selected, negatives caught and missed, recall, and precision at 5% through 30% capacity |
| [`calibration.csv`](../../output/evaluation/calibration.csv) | Predicted and observed negative rates for ten groups ordered by model score |
| [`errors_by_rating.csv`](../../output/evaluation/errors_by_rating.csv) | Selection and miss counts by star rating at the 10% reply limit |
| [`errors_by_product.csv`](../../output/evaluation/errors_by_product.csv) | Product-level recall, miss counts, and negative rates at the 10% reply limit |
| [`subgroup_audit.csv`](../../output/evaluation/subgroup_audit.csv) | Group sizes, recall, precision, share of replies going to reviews rated 3–5 stars, observed and predicted negative rates, and product-bootstrap intervals |
| [`subgroup_gaps.csv`](../../output/evaluation/subgroup_gaps.csv) | Differences from the reference group, paired bootstrap intervals, and flags for gaps over 5 percentage points or intervals that exclude zero |
| [`figures/`](../../output/evaluation/figures/) | PNG charts for the capacity trade-off, calibration, selection by star rating, and the subgroup audit |

CSV rates are proportions. For example, `0.679198` means 67.9%. The model's probabilities are evaluated as probabilities. Dictionary scores are used for ranking, so their probability-metric cells are blank.

The subgroup script defaults to 2,000 bootstrap draws with seed 2026. Each draw samples 13 products with replacement and reapplies the top-10% reply rule. Bootstrap intervals are conditional on the fitted model and the observed product sample. If a draw has no reviews in a group, or no negatives or selected reviews for the relevant metric, that metric is undefined for the draw. Both CSVs record the number of valid draws. Positive gaps mean the named group has a higher rate than its reference. The calibration gap is predicted minus observed.
