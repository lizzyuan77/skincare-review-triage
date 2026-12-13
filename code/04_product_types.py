"""Rating spread and complaint words by product type. Run from the repository root."""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
r = pd.read_parquet('data/clean/reviews_clean.parquet')
r['group'] = np.where(r.cat1=='Makeup', 'Makeup', np.where(r.cat1.isin(['Skincare','Men']), 'Skincare', 'Other'))
names = {'Face':'Face makeup','Eye':'Eye makeup','Lip':'Lip makeup','Accessories':'Makeup accessories','Eye Care':'Eye care'}
c = r.groupby(['group','cat2']).agg(reviews=('rating','size'), sd=('rating','std'), mean=('rating','mean'), neg=('neg','mean')).reset_index().query('reviews >= 500 and group != "Other"').sort_values('sd', ascending=False)
print('SPREAD', json.dumps([{'category': names.get(x.cat2, x.cat2), 'group': x.group, 'reviews': int(x.reviews), 'sd': round(x.sd,2), 'mean': round(x.mean,2)} for x in c.itertuples()]))
t = r.text.str.lower()
flags = {'reaction (breakout, rash, irritation)': r'break ?out|broke (?:me )?out|rash|irritat|burn|itch|allerg|sting',
         'shade or colour': r'shade|colou?r|tone|orange|too light|too dark|match',
         'wear (lasts, smudges, flakes)': r'last|smudg|smear|flak|wear|fade|transfer|crease',
         'dryness or oiliness': r'\bdry|drying|oily|greasy|moistur',
         'packaging': r'packag|bottle|pump|tube|lid|cap\b|leak|broken'}
rows = []
for f, pat in flags.items():
    m = t.str.contains(pat)
    for gname in ['Skincare','Makeup']:
        s = r[(r.group==gname)]; mm = m[s.index]
        rows.append({'topic': f, 'group': gname, 'share_neg_mentioning': round(mm[s.neg==1].mean()*100,1), 'share_pos_mentioning': round(mm[s.neg==0].mean()*100,1)})
print('TOPICS', json.dumps(rows))
for gname in ['Skincare','Makeup']:
    s = r[r.group==gname]
    v = TfidfVectorizer(ngram_range=(1,2), min_df=5, max_df=0.9, sublinear_tf=True, stop_words='english'); X = v.fit_transform(s.text)
    w = pd.Series(LogisticRegression(C=1.0, max_iter=3000, solver='liblinear').fit(X, s.neg).coef_[0], index=v.get_feature_names_out())
    print(gname, 'TOP NEG:', ', '.join(w.sort_values(ascending=False).head(25).index))
