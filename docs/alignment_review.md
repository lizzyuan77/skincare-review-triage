# Alignment review - December 14, 2026

## Sources and preservation

Reconciled against GitHub main 1903f8b. Preserved all existing teammate files, including EDA v1.3, summary tables, figures, speaking notes, and older slide versions. Local and remote cleaned data, product split, and saved model match byte-for-byte. The original Downloads checkout was not reset or rewritten.

## Consistent results

Development 51 products / 19,773 reviews; holdout 13 / 4,567; full sample 64 / 24,340. Teammate EDA table C01 matches slide 2 (makeup 13.42%, skincare 10.08%, Bath & Body 5.22%, Men 4.76%). Stage-4 model results match slide 3. New product-signal and learning-curve summary tables agree with slide 4. The full deck's actual order is 1 through 5, and its original content and layout are preserved.

## Definitions that must stay separate

1. Final raw score vs second-stage recalibrated reference: stage-4 eye-product prediction is about 25%, stage-6 reference about 28%. Do not attribute both to identical raw probabilities.
2. Product error 1.6188 -> 0.8925 points is a reduction of about 45%, not exactly half. Recall 67.9 -> 67.4% does not improve. Product mood is mean log-odds of other reviews, not mean star rating.
3. Other reviews must exist at scoring time. The batch product signal contains no target stars but has not been validated with chronological availability.
4. Personal dictionary baseline differs from the group baseline because of tie-breaking. Group recall 25.6%; personal recall 26.8%. Slide-5 monetary returns and slide-4 dictionary CI use the personal implementation.
5. A learning-curve draw range is not a confidence interval. The same holdout is reused throughout these extensions, so results are exploratory.
6. Scenario value is not observed profit. The retention benefit is assumed. A calibrated score plus an expected-value threshold does not guarantee nonnegative realized or population value.
7. Individual ordered-logit analysis is local only. It is not a group model and does not replace the saved binary model.

## Documents and reproducibility

The Word modelling report is byte-identical to the version already on GitHub; it does not contain the new extension write-up claimed in earlier handoff notes. Existing Word/PDF guides and reports are historical source documents. Use current CSVs and READMEs for the latest results.

The new scripts' syntax and saved-output consistency were checked. Full model fitting and R EDA were not rerun during this synchronization: the current Python runtime lacks scikit-learn. Existing generated outputs are retained. The two new Python scripts now create their output directories if needed.
