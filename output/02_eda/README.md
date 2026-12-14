# 2. Exploratory data analysis

Written by `code/02_eda.py`.

- `eda_summary.txt`: everything the script prints (rating counts, categories, price, text length, text flags, sample reviews)
- `ratings.csv`: number of reviews at each star rating
- `negative_rate_by_category.csv`: share of 1-2 star reviews by product category (categories with at least 90 reviews)

Main numbers: 24,340 reviews, 64 products, one brand (Clinique); 10.7% negative. 56 of the 64 products appear in both halves of the Hugging Face train/test split, so we split by product ourselves.
