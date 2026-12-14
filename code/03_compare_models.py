"""Step 3. Build and compare models: negative-word dictionary vs TF-IDF logistic regression.

All models are scored with 5-fold cross-validation grouped by product (no product is in both
the training and the scoring folds); a random split is shown for comparison.
Input:  data/clean/reviews_clean.parquet
Output: output/03_compare_models/model_comparison.csv, capture_curve.csv, calibration.csv,
        top_words.csv, review_predictions.csv, run_log.txt (everything printed below)
Run from the repository root:  python code/03_compare_models.py
"""
import pandas as pd, numpy as np, builtins, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from scipy import sparse
OUT = 'output/03_compare_models/'
log = open(OUT + 'run_log.txt', 'w')
def print(*a):  # print to the screen and to run_log.txt
    builtins.print(*a); builtins.print(*a, file=log)
r = pd.read_parquet('data/clean/reviews_clean.parquet')
r = r[r.final_test == 0].reset_index(drop=True)   # the 13 held-out products are kept for step 4 only
print('Training products:', r.product_id.nunique(), '| reviews:', len(r), '| negative share:', round(r.neg.mean()*100, 1), '%')
y = r.neg.to_numpy(); g = r.product_id.to_numpy(); t = r.text.str.lower()

# Dictionary written before modelling (not chosen from the data)
NEG = ['disappoint','return','refund','waste','terrible','awful','horrible','worst','hate','broke out','break out','breakout',
       'rash','irritat','burn','itch','allerg','sting','dried out','drying','greasy','sticky','smell','oxidiz','cakey','patchy',
       'flak','smudge','smear','not worth','not work',"didn't work","doesn't work",'did not work','does not work','no difference',
       'not impressed','would not','will not','never again','not buy','not repurchase','unfortunately','gimmick','fake','broken','leak']
def neg_count(s): return sum(s.count(w) for w in NEG)
r['dict_count'] = t.apply(neg_count)
r['neg_words_any'] = (r.dict_count>0).astype(int)

hand = ['free_sample','mentions_skin_type','mentions_reaction','mentions_price','mentions_return']
cat = pd.get_dummies(r.cat2.fillna('NA'), prefix='cat', dtype=float)
r['log_price'] = np.log(r.price); r['len100'] = r.n_chars/100

def dense(cols, extra=None):
    X = r[cols].to_numpy(float)
    if extra is not None: X = np.hstack([X, extra.to_numpy(float)])
    return X

def run(name, make_X, splitter, C=1.0):
    p = np.zeros(len(r))
    for trn, tst in splitter:
        Xtr, Xte = make_X(trn, tst)
        m = LogisticRegression(C=C, max_iter=3000, solver='liblinear'); m.fit(Xtr, y[trn]); p[tst] = m.predict_proba(Xte)[:,1]
    k = int(round(0.10*len(r))); top = np.argsort(-p)[:k]
    return dict(model=name, auc=roc_auc_score(y,p), logloss=log_loss(y,p), brier=brier_score_loss(y,p),
                precision_top10=y[top].mean(), recall_top10=y[top].sum()/y.sum()), p

def std(trn, tst, X):
    mu, sd = X[trn].mean(0), X[trn].std(0)+1e-9; return (X[trn]-mu)/sd, (X[tst]-mu)/sd

def tfidf_maker(extra_cols=None, extra_cat=False):
    def f(trn, tst):
        v = TfidfVectorizer(ngram_range=(1,2), min_df=5, max_df=0.9, sublinear_tf=True, strip_accents='unicode')
        A = v.fit_transform(r.text.iloc[trn]); B = v.transform(r.text.iloc[tst])
        if extra_cols:
            X = dense(extra_cols, cat if extra_cat else None); a, b = std(trn, tst, X)
            A = sparse.hstack([A, sparse.csr_matrix(a)]).tocsr(); B = sparse.hstack([B, sparse.csr_matrix(b)]).tocsr()
        return A, B
    return f

models = [
 ('1 Base rate only', lambda trn,tst: (np.ones((len(trn),1)), np.ones((len(tst),1)))),
 ('2 Dictionary count', lambda trn,tst: std(trn,tst, dense(['dict_count']))),
 ('3 Dictionary + hand flags', lambda trn,tst: std(trn,tst, dense(['dict_count']+hand+['len100']))),
 ('4 Dictionary + flags + product (category, price)', lambda trn,tst: std(trn,tst, dense(['dict_count']+hand+['len100','log_price'], cat))),
 ('5 TF-IDF words + word pairs', tfidf_maker()),
 ('6 TF-IDF + flags + product', tfidf_maker(['dict_count']+hand+['len100','log_price'], True)),
]
res = []; preds = {}
for split_name, spl in [('grouped by product', list(GroupKFold(5).split(r, y, g))), ('random', list(StratifiedKFold(5, shuffle=True, random_state=42).split(r, y)))]:
    for name, mk in models:
        out, p = run(name, mk, spl); out['cv'] = split_name; res.append(out); preds[(split_name,name)] = p
R = pd.DataFrame(res)[['cv','model','auc','logloss','brier','precision_top10','recall_top10']].round(3)
print(R.to_string(index=False)); R.to_csv(OUT + 'model_comparison.csv', index=False)

# keyword baseline as a pure ranking rule (no model): rank by dictionary count, random tie-break
rng = np.random.default_rng(0); score = r.dict_count + rng.random(len(r))*0.01; k = int(round(0.1*len(r))); top = np.argsort(-score.to_numpy())[:k]
print('\nRule: respond to top 10% by negative-word count -> precision', round(y[top].mean(),3), 'recall', round(y[top].sum()/y.sum(),3))
print('Random 10% -> precision', round(y.mean(),3), 'recall 0.10')

# top words from a TF-IDF model fitted on all reviews
v = TfidfVectorizer(ngram_range=(1,2), min_df=5, max_df=0.9, sublinear_tf=True, strip_accents='unicode'); X = v.fit_transform(r.text)
m = LogisticRegression(C=1.0, max_iter=3000, solver='liblinear').fit(X, y); w = pd.Series(m.coef_[0], index=v.get_feature_names_out())
print('\nVocabulary size:', X.shape[1], '| avg non-zero terms per review:', round(X.getnnz(1).mean(),1))
print('\nTOP WORDS PUSHING TOWARD NEGATIVE:', ', '.join(w.sort_values(ascending=False).head(30).index))
print('\nTOP WORDS PUSHING TOWARD POSITIVE:', ', '.join(w.sort_values().head(30).index))
pd.DataFrame({'negative_terms': w.sort_values(ascending=False).head(40).index, 'neg_coef': w.sort_values(ascending=False).head(40).values.round(2),
              'positive_terms': w.sort_values().head(40).index, 'pos_coef': w.sort_values().head(40).values.round(2)}).to_csv(OUT + 'top_words.csv', index=False)

# the chosen model is model 5 (highest grouped-CV AUC); p_hat is its out-of-fold predicted probability
CHOSEN = '5 TF-IDF words + word pairs'
r['p_hat'] = preds[('grouped by product', CHOSEN)]
print('\nCalibration by decile (grouped CV, model 5):'); r['dec'] = pd.qcut(r.p_hat.rank(method='first'), 10, labels=False)+1
cal = r.groupby('dec').agg(predicted=('p_hat','mean'), actual=('neg','mean')).round(3); print(cal.T.to_string()); cal.to_csv(OUT + 'calibration.csv')
print('\nNegative reviews the model ranks lowest (missed):')
for s in r[r.neg==1].sort_values('p_hat').head(4).itertuples(): print('-', s.rating, round(s.p_hat,3), '|', s.text[:200])
r[['product_id','product_name','rating','neg','text','p_hat','dict_count']+hand].to_csv(OUT + 'review_predictions.csv', index=False)

# capture curve: share of all negative reviews found if the team answers the top X% (grouped CV)
tf = preds[('grouped by product', CHOSEN)]
rows = []
for cap in [5,10,15,20,25,30]:
    k = int(round(cap/100*len(r)))
    for name, sc in [('TF-IDF model', tf), ('Negative-word dictionary', score.to_numpy())]:
        top = np.argsort(-sc)[:k]; rows.append({'capacity_pct': cap, 'method': name, 'found_pct': round(y[top].sum()/y.sum()*100,1)})
    rows.append({'capacity_pct': cap, 'method': 'Random', 'found_pct': float(cap)})
cc = pd.DataFrame(rows); cc.to_csv(OUT + 'capture_curve.csv', index=False)
print('\nCapture curve (% of negative reviews found):'); print(cc.pivot(index='method', columns='capacity_pct', values='found_pct').to_string())
log.close()
