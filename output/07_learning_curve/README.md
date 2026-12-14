# 7. Learning curve

Written by `code/07_learning_curve.py`. The final model specification is trained on random subsets of the 51 training products (10 draws per size) and always scored on the same 13 held-out products.

| Training products | Reviews (median) | Found at 10% (mean, range) | AUC (mean) |
| --- | --- | --- | --- |
| 5 | 2,066 | 47% (38–55) | 0.849 |
| 10 | 4,234 | 57% (53–61) | 0.899 |
| 20 | 8,409 | 63% (56–66) | 0.925 |
| 30 | 11,427 | 64% (61–67) | 0.932 |
| 40 | 14,858 | 66% (63–68) | 0.936 |
| 51 | 19,773 | 68% | 0.944 |

Most of the gain comes from the first 20 products; after that each extra 10 products adds about 1–2 points. More products of this brand would help a little; the bigger open question is other brands.

Files: `learning_curve.csv`, `learning_curve_summary.csv`, `figure_learning_curve.png`.

## Interpretation limits

The band is the minimum-to-maximum range over ten random training-product subsets at each size (one fit at 51), not a 95% confidence interval. All fits reuse the same 13 test products. Product count and review count change together, so this does not isolate the effect of product diversity or establish that collecting other brands will improve performance.
