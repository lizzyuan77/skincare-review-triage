"""Step 6. Can a product-level signal fix under-prediction for complaint-heavy products?

The review model reads each review alone, so it misses that some products draw far more complaints.
We add a product signal in a second-stage logit on top of the review score z = logit(p):
  - product_mood: mean z of the product's OTHER reviews (leave-one-out). Built from review text only,
    so it uses no star ratings and is available for a new product as soon as it has a few reviews.
  - catalogue rating: the product's average star rating in the Sephora catalogue. CAUTION: this average
    is computed from the same reviews' stars, so it leaks the outcome; shown only as an upper bound.
Stage 1 scores: out-of-fold (grouped by product) on the 51 training products; the final model on the 13 held-out.
Stage 2 is fitted on training products only, then applied once to the held-out products.
Input:  data/clean/reviews_clean.parquet
Output: output/06_product_signal/results.csv, by_product.csv, stage2_coefficients.csv, figure_product_calibration.png
Run from the repository root:  python code/06_product_signal.py
"""
import pandas as pd, numpy as np, warnings, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
OUT = 'output/06_product_signal/'
from pathlib import Path
Path(OUT).mkdir(parents=True, exist_ok=True)
r = pd.read_parquet('data/clean/reviews_clean.parquet').reset_index(drop=True)
def vec(): return TfidfVectorizer(ngram_range=(1,2), min_df=5, max_df=0.9, sublinear_tf=True, strip_accents='unicode')
def mdl(): return LogisticRegression(C=10, solver='liblinear', max_iter=3000)

tr = r[r.final_test == 0]; te = r[r.final_test == 1]
r['p1'] = np.nan
for a, b in GroupKFold(5).split(tr, tr.neg, tr.product_id):
    v = vec(); m = mdl().fit(v.fit_transform(tr.text.iloc[a]), tr.neg.iloc[a])
    r.loc[tr.index[b], 'p1'] = m.predict_proba(v.transform(tr.text.iloc[b]))[:, 1]
v = vec(); m = mdl().fit(v.fit_transform(tr.text), tr.neg)
r.loc[te.index, 'p1'] = m.predict_proba(v.transform(te.text))[:, 1]

r['z'] = np.log(r.p1.clip(1e-4, 1 - 1e-4) / (1 - r.p1.clip(1e-4, 1 - 1e-4)))
g = r.groupby('product_id').z
n = g.transform('size'); s = g.transform('sum')
r['product_mood'] = np.where(n > 1, (s - r.z) / (n - 1).clip(lower=1), r.loc[r.final_test == 0, 'z'].mean())
r['catalogue_rating'] = r.prod_rating.fillna(r.loc[r.final_test == 0, 'prod_rating'].mean())   # 1 product (3 reviews) has no catalogue rating

TRN, TST = r.final_test == 0, r.final_test == 1
specs = {'Review text only (current model)': ['z'],
         '+ product mood (leak-free)': ['z', 'product_mood'],
         '+ catalogue rating (leaks outcome)': ['z', 'catalogue_rating'],
         '+ both': ['z', 'product_mood', 'catalogue_rating']}
y = r.loc[TST, 'neg'].to_numpy(); k = int(round(0.1 * TST.sum()))
rows, coefs = [], []
for name, cols in specs.items():
    X = r[cols].to_numpy(); mu, sd = X[TRN].mean(0), X[TRN].std(0)
    st2 = LogisticRegression(C=1e6, max_iter=1000).fit((X[TRN] - mu) / sd, r.loc[TRN, 'neg'])
    p = st2.predict_proba((X[TST] - mu) / sd)[:, 1]; r.loc[TST, 'p_' + name] = p
    top = np.argsort(-p)[:k]
    bp = pd.DataFrame({'pid': r.loc[TST, 'product_id'], 'y': y, 'p': p}).groupby('pid').agg(n=('y', 'size'), a=('y', 'mean'), q=('p', 'mean'))
    rows.append(dict(model=name, auc=roc_auc_score(y, p), recall_top10=y[top].sum() / y.sum(), logloss=log_loss(y, p),
                     product_calibration_error_pts=(abs(bp.a - bp.q) * bp.n).sum() / bp.n.sum() * 100))
    coefs += [dict(model=name, variable=c, coef_per_sd=b) for c, b in zip(cols, st2.coef_[0])]
R = pd.DataFrame(rows).round(4); R.to_csv(OUT + 'results.csv', index=False)
pd.DataFrame(coefs).round(3).to_csv(OUT + 'stage2_coefficients.csv', index=False)
pd.set_option('display.width', 200); print(R.to_string(index=False)); print(pd.DataFrame(coefs).round(3).to_string(index=False))

base, mood = 'p_Review text only (current model)', 'p_+ product mood (leak-free)'
BP = r[TST].groupby('product_name').agg(reviews=('neg', 'size'), actual_pct=('neg', 'mean'), text_only_pct=(base, 'mean'), with_mood_pct=(mood, 'mean'))
BP[['actual_pct', 'text_only_pct', 'with_mood_pct']] *= 100; BP = BP.round(1).sort_values('reviews', ascending=False)
BP.to_csv(OUT + 'by_product.csv'); print(BP.to_string())

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(7, 5.2)); mx = max(BP.actual_pct.max(), BP.with_mood_pct.max(), BP.text_only_pct.max()) * 1.1
ax.plot([0, mx], [0, mx], color='#999', lw=0.8, ls='--'); ax.text(mx * 0.62, mx * 0.5, 'perfect calibration', color='#777')
sz = 15 + BP.reviews / 8
ax.scatter(BP.actual_pct, BP.text_only_pct, s=sz, facecolors='none', edgecolors='#8c8c8c', label='Review text only')
ax.scatter(BP.actual_pct, BP.with_mood_pct, s=sz, color='#1f6fd1', alpha=0.8, label='+ product mood')
for nm, row in BP.iterrows():
    ax.plot([row.actual_pct] * 2, [row.text_only_pct, row.with_mood_pct], color='#1f6fd1', lw=0.6, alpha=0.5)
top_miss = BP.loc[(BP.actual_pct - BP.text_only_pct).idxmax()]
ax.annotate(top_miss.name[:32] + '...', (top_miss.actual_pct, top_miss.with_mood_pct), xytext=(-170, 10), textcoords='offset points', fontsize=9, color='#333', arrowprops=dict(arrowstyle='-', color='#999', lw=0.6))
ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_xlabel('Actual share negative (%)'); ax.set_ylabel('Average predicted risk (%)')
ax.legend(frameon=False, loc='upper left'); ax.set_title('Adding product mood pulls complaint-heavy products toward the diagonal\n13 held-out products; circle size = number of reviews', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(OUT + 'figure_product_calibration.png', dpi=200); plt.close(fig)
