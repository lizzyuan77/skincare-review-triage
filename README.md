# Skincare review triage

AEDS 6300 Econometrics I, Group 9 final project.

A customer-care team can respond personally to only 10% of reviews. Which ones should it answer? We predict whether a review is negative (1 or 2 stars) from its text, compare a negative-word dictionary with a TF-IDF logistic regression, and look at how complaints differ between skincare and makeup.

## Data

`soma-skincare-qa` on Hugging Face: https://huggingface.co/datasets/NeilFarmer/soma-skincare-qa

The file mixes four row types (consumer reviews, products, ingredients, expert tips). We use the 24,340 Clinique reviews left after removing duplicates, merged with product price and category on `product_id`. The dataset has no stated license; it is copied here for coursework only, with credit to the source above.

## How to run

```
pip install -r requirements.txt
python code/01_build_and_explore.py   # cleans reviews, merges products -> data/clean/
python code/02_first_models.py        # dictionary vs TF-IDF, grouped cross-validation -> output/tables/
python code/03_chart_data.py          # numbers behind the charts
python code/04_product_types.py       # rating spread and complaint topics by product type
```

Run every script from the repository root.

## Folders

| Folder | Contents | Who edits |
| --- | --- | --- |
| `data/raw/` | The two Hugging Face files | Nobody: never edit |
| `data/clean/` | Built by the code | The code only |
| `code/` | Shared analysis scripts | Anyone, through a pull request |
| `output/` | Tables and figures built by the code | The code only |
| `reports/<name>/` | Each member's own report | That member only |

## Rules

1. Never edit raw data by hand; change the code instead.
2. Changes to `code/` go through a pull request that another member reviews.
3. Keep random seeds fixed so everyone gets the same numbers.
4. Write only in your own `reports/` folder.

## Main results so far

- 10.7% of reviews are negative.
- Grouped by product, TF-IDF logistic regression reaches AUC 0.94; the dictionary reaches 0.67.
- Answering the 10% highest-risk reviews, the model finds 63% of negative reviews; the dictionary finds 29%.
