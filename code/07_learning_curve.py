"""Step 7. Learning curve: would more products make the model better?

Train the final model specification on a random subset of the 51 training products
(5, 10, 20, 30, 40 or all 51; 10 random draws per size, fixed seed) and score the SAME 13 held-out products.
If the curve has flattened, collecting more reviews of this brand adds little.
Input:  data/clean/reviews_clean.parquet
Output: output/07_learning_curve/learning_curve.csv, learning_curve_summary.csv, figure_learning_curve.png
Run from the repository root:  python code/07_learning_curve.py
"""
import pandas as pd, numpy as np, warnings, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
OUT = 'output/07_learning_curve/'
from pathlib import Path
Path(OUT).mkdir(parents=True, exist_ok=True)
r = pd.read_parquet('data/clean/reviews_clean.parquet')
tr, te = r[r.final_test == 0], r[r.final_test == 1]
y = te.neg.to_numpy(); k = int(round(0.1 * len(te)))
prods = np.array(sorted(tr.product_id.unique())); rng = np.random.default_rng(2026)
rows = []
for size in [5, 10, 20, 30, 40, 51]:
    for draw in range(1 if size == 51 else 10):
        pick = prods if size == 51 else rng.choice(prods, size, replace=False)
        s = tr[tr.product_id.isin(pick)]
        if s.neg.nunique() < 2: continue
        v = TfidfVectorizer(ngram_range=(1,2), min_df=5, max_df=0.9, sublinear_tf=True, strip_accents='unicode')
        m = LogisticRegression(C=10, solver='liblinear', max_iter=3000).fit(v.fit_transform(s.text), s.neg)
        p = m.predict_proba(v.transform(te.text))[:, 1]; top = np.argsort(-p)[:k]
        rows.append(dict(products=size, draw=draw, train_reviews=len(s), auc=roc_auc_score(y, p), recall_top10=y[top].sum() / y.sum()))
L = pd.DataFrame(rows); L.round(4).to_csv(OUT + 'learning_curve.csv', index=False)
S = L.groupby('products').agg(train_reviews=('train_reviews', 'median'), auc=('auc', 'mean'), auc_lo=('auc', 'min'), auc_hi=('auc', 'max'),
                              recall=('recall_top10', 'mean'), recall_lo=('recall_top10', 'min'), recall_hi=('recall_top10', 'max')).reset_index()
S.round(4).to_csv(OUT + 'learning_curve_summary.csv', index=False); print(S.round(3).to_string(index=False))

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.fill_between(S.products, S.recall_lo * 100, S.recall_hi * 100, color='#1f6fd1', alpha=0.15, lw=0)
ax.plot(S.products, S.recall * 100, color='#1f6fd1', lw=2.6, marker='o')
for _, row in S.iterrows():
    ax.annotate(f"{row.recall * 100:.0f}%", (row.products, row.recall * 100), xytext=(0, 9), textcoords='offset points', ha='center', color='#1f6fd1')
ax.set_ylim(0, 100); ax.set_xlim(0, 55); ax.set_xticks(S.products)
ax.set_xlabel('Training products'); ax.set_ylabel('Negative reviews found at 10% capacity (%)')
ax.set_title('Big gains up to about 20 products, smaller but steady gains after\nSame 13 held-out products; band = 10 random draws; 51 products = 19,773 reviews', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(OUT + 'figure_learning_curve.png', dpi=200); plt.close(fig)
