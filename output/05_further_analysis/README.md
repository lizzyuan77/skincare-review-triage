# 5. Further analysis

Written by `code/05_product_types.py`.

- `rating_spread.csv`: standard deviation and mean of ratings by category
- `rating_spread_tests.csv`: tests of whether makeup ratings are more spread out than skincare ratings, across all reviews and across products
- `complaint_topics.csv`: share of negative and positive reviews mentioning reactions, shade, wear, dryness, packaging
- `top_negative_words.txt`: words that predict a negative review, fitted separately for skincare and makeup

Main numbers: rating SD is 1.19 for makeup and 1.12 for skincare (Levene p = 0.004), but comparing one SD per product (46 products with at least 30 reviews) the difference is not significant (Mann-Whitney p = 0.39). 28.9% of negative skincare reviews mention a reaction vs 18.8% of positive ones; shade and wear come up mostly in makeup reviews.

Still to add: decision analysis (expected value of replying, using cost $6, follow-up $2, customer value $50) and the free-sample check.
