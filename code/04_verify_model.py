"""Step 4. Verify the chosen model on the 13 held-out products, once.

Chosen in step 3 (03b_tune_text_models.py): TF-IDF of words and word pairs (min_df 5),
logistic regression with C = 10. It is fitted on all 51 training products and then scores
the 13 products set aside in final_test, which no model has seen. The dictionary rule is
scored on the same reviews for comparison.
Input:  data/clean/reviews_clean.parquet
Output: models/final_tfidf_logit.joblib (fitted vectorizer + model),
        output/04_verify_model/test_results.csv, capture_curve.csv, calibration.csv,
        test_by_product.csv, test_predictions.csv, run_log.txt
Run from the repository root:  python code/04_verify_model.py
"""
import pandas as pd, numpy as np, builtins, warnings; warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
OUT = 'output/04_verify_model/'
log = open(OUT + 'run_log.txt', 'w')
def print(*a):
    builtins.print(*a); builtins.print(*a, file=log)

r = pd.read_parquet('data/clean/reviews_clean.parquet')
tr, te = r[r.final_test == 0], r[r.final_test == 1].copy()
print('Train:', tr.product_id.nunique(), 'products,', len(tr), 'reviews | Test:', te.product_id.nunique(), 'products,', len(te), 'reviews,', round(te.neg.mean()*100, 1), '% negative')

v = TfidfVectorizer(ngram_range=(1,2), min_df=5, max_df=0.9, sublinear_tf=True, strip_accents='unicode')
m = LogisticRegression(C=10, solver='liblinear', max_iter=3000).fit(v.fit_transform(tr.text), tr.neg)
te['p_hat'] = m.predict_proba(v.transform(te.text))[:, 1]

# save the fitted TF-IDF vectorizer and logistic regression together, so others can score reviews without retraining
import joblib, sklearn, os
os.makedirs('models', exist_ok=True)
joblib.dump({'vectorizer': v, 'model': m, 'sklearn_version': sklearn.__version__,
             'trained_on': 'final_test == 0 (51 products, 19,773 reviews)'}, 'models/final_tfidf_logit.joblib')

NEG = ['disappoint','return','refund','waste','terrible','awful','horrible','worst','hate','broke out','break out','breakout',
       'rash','irritat','burn','itch','allerg','sting','dried out','drying','greasy','sticky','smell','oxidiz','cakey','patchy',
       'flak','smudge','smear','not worth','not work',"didn't work","doesn't work",'did not work','does not work','no difference',
       'not impressed','would not','will not','never again','not buy','not repurchase','unfortunately','gimmick','fake','broken','leak']
te['dict_count'] = te.text.str.lower().apply(lambda s: sum(s.count(w) for w in NEG))
te['dict_score'] = te.dict_count + np.random.default_rng(0).random(len(te))*0.01   # random tie-break

y = te.neg.to_numpy()
def found(score, cap):
    k = int(round(cap/100*len(te))); top = np.argsort(-score)[:k]; return y[top].sum()/y.sum(), y[top].mean()
rows = []
for name, s in [('TF-IDF model', te.p_hat.to_numpy()), ('Negative-word dictionary', te.dict_score.to_numpy())]:
    rec, prec = found(s, 10)
    rows.append(dict(method=name, auc=roc_auc_score(y, s), recall_top10=rec, precision_top10=prec,
                     logloss=log_loss(y, s) if name.startswith('TF') else np.nan, brier=brier_score_loss(y, s) if name.startswith('TF') else np.nan))
R = pd.DataFrame(rows).round(3); R.to_csv(OUT + 'test_results.csv', index=False)
print('\nHELD-OUT RESULTS'); print(R.to_string(index=False))

cc = pd.DataFrame([dict(capacity_pct=c, method=n, found_pct=round(found(s, c)[0]*100, 1))
                   for c in [5,10,15,20,25,30] for n, s in [('TF-IDF model', te.p_hat.to_numpy()), ('Negative-word dictionary', te.dict_score.to_numpy())]])
cc.to_csv(OUT + 'capture_curve.csv', index=False)
print('\nCAPTURE CURVE (% of negative reviews found)'); print(cc.pivot(index='method', columns='capacity_pct', values='found_pct').to_string())

te['decile'] = pd.qcut(te.p_hat.rank(method='first'), 10, labels=False) + 1
cal = te.groupby('decile').agg(reviews=('neg','size'), predicted=('p_hat','mean'), actual=('neg','mean')).round(3)
cal.to_csv(OUT + 'calibration.csv')
print('\nCALIBRATION (mean predicted vs actual share negative, by decile of predicted risk)'); print(cal.T.to_string())
print('mean predicted', round(te.p_hat.mean(), 3), 'vs actual', round(te.neg.mean(), 3))

bp = te.groupby('product_name').apply(lambda g: pd.Series(dict(reviews=len(g), negatives=int(g.neg.sum()), actual_neg_pct=g.neg.mean()*100,
        predicted_neg_pct=g.p_hat.mean()*100, auc=roc_auc_score(g.neg, g.p_hat) if 0 < g.neg.sum() < len(g) else np.nan))).round(1)
bp = bp.sort_values('reviews', ascending=False); bp.to_csv(OUT + 'test_by_product.csv')
print('\nBY PRODUCT'); print(bp.to_string())

k = int(round(0.1*len(te))); te['answered_at_10pct'] = te.p_hat.rank(ascending=False, method='first') <= k
te[['product_id','product_name','rating','neg','text','p_hat','dict_count','answered_at_10pct']].to_csv(OUT + 'test_predictions.csv', index=False)
miss = te[(te.neg==1) & ~te.answered_at_10pct].sort_values('p_hat')
print('\nMISSED NEGATIVE REVIEWS (lowest predicted risk):')
for s in miss.head(5).itertuples(): print('-', int(s.rating), round(s.p_hat, 3), '|', s.text[:200])
fp = te[(te.neg==0) & te.answered_at_10pct].sort_values('p_hat', ascending=False)
print('\nPOSITIVE REVIEWS THE MODEL WOULD ANSWER (highest predicted risk):')
for s in fp.head(5).itertuples(): print('-', int(s.rating), round(s.p_hat, 3), '|', s.text[:200])
log.close()
