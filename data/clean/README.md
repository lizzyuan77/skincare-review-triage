# Clean data

Built by `code/01_clean_data.py`. Do not edit by hand.

- `reviews_clean.parquet`: one row per review (24,340). Each review has its product's details joined on `product_id`.
- `products.csv`: one row per product in the Sephora catalogue (8,494 products, 304 brands; only the 64 Clinique products have reviews).
- `ingredients.csv`: the 64 ingredients from the ingredient rows, with their function and safety rating.

## Variables in `reviews_clean.parquet`

| Group | Variables |
| --- | --- |
| Review | `rating` (1-5 stars), `neg` (1 if 1-2 stars, the outcome we predict), `text` (after the encoding repair; `text_raw` is the original), `n_chars`, `n_words`, `enc_fixed` |
| Text flags (1 if the text matches the keyword list in `code/01_clean_data.py`) | `free_sample`, `mentions_skin_type`, `mentions_reaction`, `mentions_price`, `mentions_return` |
| Final test split | `final_test`: 1 for the 13 products held out for step 4 (4,567 reviews, 8.7% negative); 0 for the other 51 (19,773 reviews, 11.2% negative). Never use `final_test == 1` rows to build, tune or choose a model. |
| Other | `hf_split`: which Hugging Face file the row came from; not used for modelling |
| Product | `product_id`, `product_name`, `category`, `cat1`-`cat3` (e.g. Makeup > Face > Foundation), `price`, `prod_rating` (average), `prod_n_reviews` |
| Ingredients | `n_ingredients`, `n_known_ingredients` (matched to the ingredient table), `n_risky_ingredients` (Moderate or High Risk), `n_preservative`, `n_exfoliant`, `n_uv_filter`, `n_surfactant`, `has_drying_alcohol`, `has_spf` |
| Highlights (22 of 64 products have them) | `n_highlights`, `hl_fragrance_free`, `hl_oil_free` |

`has_fragrance`, `n_fragrance` and `hl_for_sensitive` are 0 for every Clinique product, so they carry no information in our sample.

Product variables take only 64 different values (one per product), so for these the effective sample size is 64 products, not 24,340 reviews. Use standard errors clustered by product.
