"""Numbers behind the charts in the data guide. Run from the repository root."""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
r = pd.read_parquet('data/clean/reviews_clean.parquet').reset_index(drop=True); y = r.neg.to_numpy()
print('RATINGS', json.dumps([{'stars': int(k), 'reviews': int(v)} for k, v in r.rating.value_counts().sort_index().items()]))
c = r.groupby('cat2').agg(reviews=('neg','size'), neg=('neg','mean')).query('reviews >= 90').sort_values('neg', ascending=False)
print('CATEGORIES', json.dumps([{'category': k, 'reviews': int(v.reviews), 'neg_pct': round(v.neg*100,1)} for k, v in c.iterrows()]))
print('overall', round(y.mean()*100,1))
# capture curve: grouped CV TF-IDF vs dictionary rule vs random
NEG = ['disappoint','return','refund','waste','terrible','awful','horrible','worst','hate','broke out','break out','breakout','rash','irritat','burn','itch','allerg','sting','dried out','drying','greasy','sticky','smell','oxidiz','cakey','patchy','flak','smudge','smear','not worth','not work',"didn't work","doesn't work",'did not work','does not work','no difference','not impressed','would not','will not','never again','not buy','not repurchase','unfortunately','gimmick','fake','broken','leak']
t = r.text.str.lower(); dcount = t.apply(lambda s: sum(s.count(w) for w in NEG)).to_numpy()
p = np.zeros(len(r))
for trn, tst in GroupKFold(5).split(r, y, r.product_id):
    v = TfidfVectorizer(ngram_range=(1,2), min_df=5, max_df=0.9, sublinear_tf=True, strip_accents='unicode')
    m = LogisticRegression(C=1.0, max_iter=3000, solver='liblinear').fit(v.fit_transform(r.text.iloc[trn]), y[trn]); p[tst] = m.predict_proba(v.transform(r.text.iloc[tst]))[:,1]
rng = np.random.default_rng(0); dscore = dcount + rng.random(len(r))*0.01
rows = []
for cap in [5,10,15,20,25,30]:
    k = int(round(cap/100*len(r)))
    for name, s in [('TF-IDF model', p), ('Negative-word dictionary', dscore)]:
        top = np.argsort(-s)[:k]; rows.append({'capacity': cap, 'method': name, 'found_pct': round(y[top].sum()/y.sum()*100,1)})
    rows.append({'capacity': cap, 'method': 'Random', 'found_pct': float(cap)})
print('CAPTURE', json.dumps(rows))
