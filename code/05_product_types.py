"""Step 5. Further analysis: does dissatisfaction look different for skincare and makeup?

Rating spread by category (with tests of makeup vs skincare), complaint topics in negative vs
positive reviews, and the words that predict a negative review within each product type.
Input:  data/clean/reviews_clean.parquet
Output: output/05_further_analysis/rating_spread.csv, rating_spread_tests.csv, complaint_topics.csv,
        top_negative_words.txt
Run from the repository root:  python code/05_product_types.py
"""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
OUT = 'output/05_further_analysis/'
r = pd.read_parquet('data/clean/reviews_clean.parquet')
r['group'] = np.where(r.cat1=='Makeup', 'Makeup', np.where(r.cat1.isin(['Skincare','Men']), 'Skincare', 'Other'))
names = {'Face':'Face makeup','Eye':'Eye makeup','Lip':'Lip makeup','Accessories':'Makeup accessories','Eye Care':'Eye care'}
c = r.groupby(['group','cat2']).agg(reviews=('rating','size'), sd=('rating','std'), mean=('rating','mean'), neg=('neg','mean')).reset_index().query('reviews >= 500 and group != "Other"').sort_values('sd', ascending=False)
sp = pd.DataFrame([{'category': names.get(x.cat2, x.cat2), 'group': x.group, 'reviews': int(x.reviews), 'sd': round(x.sd,2), 'mean': round(x.mean,2)} for x in c.itertuples()])
sp.to_csv(OUT + 'rating_spread.csv', index=False); print('RATING SPREAD'); print(sp.to_string(index=False))

# is the spread really different? (1) all reviews, (2) one SD per product, products with 30+ reviews
mk, sk = r[r.group=='Makeup'], r[r.group=='Skincare']
lev = stats.levene(mk.rating, sk.rating)  # Brown-Forsythe version (centred on the median)
ps = r[r.group!='Other'].groupby(['group','product_id']).rating.agg(['std','size']).reset_index().query('size >= 30')
mw = stats.mannwhitneyu(ps[ps.group=='Makeup']['std'], ps[ps.group=='Skincare']['std'])
tests = pd.DataFrame([
    {'level': 'review', 'test': 'Levene (median-centred)', 'makeup_n': len(mk), 'skincare_n': len(sk),
     'makeup_sd': round(mk.rating.std(),2), 'skincare_sd': round(sk.rating.std(),2), 'p_value': round(lev.pvalue,3)},
    {'level': 'product (30+ reviews)', 'test': 'Mann-Whitney on product SDs', 'makeup_n': int((ps.group=='Makeup').sum()), 'skincare_n': int((ps.group=='Skincare').sum()),
     'makeup_sd': round(ps[ps.group=='Makeup']['std'].median(),2), 'skincare_sd': round(ps[ps.group=='Skincare']['std'].median(),2), 'p_value': round(mw.pvalue,3)}])
tests.to_csv(OUT + 'rating_spread_tests.csv', index=False); print('\nMAKEUP VS SKINCARE SPREAD'); print(tests.to_string(index=False))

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
tp = pd.DataFrame(rows); tp.to_csv(OUT + 'complaint_topics.csv', index=False); print('\nCOMPLAINT TOPICS'); print(tp.to_string(index=False))
words = open(OUT + 'top_negative_words.txt', 'w')
for gname in ['Skincare','Makeup']:
    s = r[r.group==gname]
    v = TfidfVectorizer(ngram_range=(1,2), min_df=5, max_df=0.9, sublinear_tf=True, stop_words='english'); X = v.fit_transform(s.text)
    w = pd.Series(LogisticRegression(C=1.0, max_iter=3000, solver='liblinear').fit(X, s.neg).coef_[0], index=v.get_feature_names_out())
    line = gname + ' top negative words: ' + ', '.join(w.sort_values(ascending=False).head(25).index)
    print(line); print(line, file=words)
words.close()
