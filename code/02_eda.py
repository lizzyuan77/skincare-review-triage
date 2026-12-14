"""Step 2. Exploratory data analysis.

Input:  data/clean/reviews_clean.parquet
Output: output/02_eda/eda_summary.txt, ratings.csv, negative_rate_by_category.csv
Run from the repository root:  python code/02_eda.py
"""
import pandas as pd, sys
pd.set_option('display.width', 250)
OUT = 'output/02_eda/'
r = pd.read_parquet('data/clean/reviews_clean.parquet')
log = open(OUT + 'eda_summary.txt', 'w')
def say(*a):
    print(*a); print(*a, file=log)

say('REVIEWS:', len(r), '| products reviewed:', r.product_id.nunique(), '| brands:', r.brand.nunique(), list(r.brand.unique()[:3]))
say('\nRATING DISTRIBUTION'); say(r.rating.value_counts().sort_index().to_string())
say('negative (1-2 stars) share:', round(r.neg.mean()*100, 1), '%')
r.rating.value_counts().sort_index().rename_axis('stars').reset_index(name='reviews').to_csv(OUT + 'ratings.csv', index=False)

both = set(r[r.hf_split=='train'].product_id) & set(r[r.hf_split=='test'].product_id)
say('\nHugging Face split:', r.hf_split.value_counts().to_dict(), '| products in both halves:', len(both), '(so we make our own split by product)')
vc = r.product_id.value_counts()
say('reviews per product: median', vc.median(), 'max', vc.max(), '| top 10 products hold', round(vc.head(10).sum()/len(r)*100, 1), '% of reviews')

c = (r.groupby(['cat1','cat2']).agg(reviews=('neg','size'), neg_pct=('neg','mean')).reset_index()
       .assign(neg_pct=lambda x: (x.neg_pct*100).round(1)).sort_values('reviews', ascending=False))
say('\nNEGATIVE RATE BY CATEGORY'); say(c.to_string(index=False))
c[c.reviews >= 90].sort_values('neg_pct', ascending=False).to_csv(OUT + 'negative_rate_by_category.csv', index=False)

say('\nTEXT LENGTH (characters):', r.n_chars.describe().round(0).to_dict())
say('PRICE ($):', r.price.describe().round(1).to_dict())
r['price_band'] = pd.qcut(r.price, 4, labels=['Q1 low','Q2','Q3','Q4 high'])
say(r.groupby('price_band', observed=True).agg(n=('neg','size'), lo=('price','min'), hi=('price','max'), neg_pct=('neg','mean'))
      .assign(neg_pct=lambda x: (x.neg_pct*100).round(1)).to_string())

say('\nNEGATIVE SHARE BY TEXT FLAG')
for f in ['free_sample','mentions_skin_type','mentions_reaction','mentions_price','mentions_return']:
    g = r.groupby(f).neg.mean()*100
    say(f'{f:20s} flagged {r[f].mean()*100:5.1f}% | neg rate if no: {g.loc[0]:5.1f}% | if yes: {g.loc[1]:5.1f}%')
r['len_q'] = pd.qcut(r.n_chars, 4, labels=['shortest','2','3','longest'])
say('\nNEGATIVE SHARE BY LENGTH QUARTER'); say((r.groupby('len_q', observed=True).neg.mean()*100).round(1).to_string())
say('\nSAMPLE NEGATIVE REVIEWS')
for s in r[r.neg==1].sample(5, random_state=1).itertuples(): say('-', s.rating, '|', s.text[:220])
log.close()
