"""Step 3b. Tune the text model: which TF-IDF settings and which classifier work best?

Every setting is scored with the same 5-fold cross-validation grouped by product,
on the 51 training products only (final_test == 0).
Main score: recall at 10% capacity (share of all negative reviews found if the team answers
the 10% of reviews the model rates riskiest). Also AUC, and log loss (lower = better probabilities).
Input:  data/clean/reviews_clean.parquet
Output: output/03_compare_models/tuning_grid.csv
Run from the repository root:  python code/03b_tune_text_models.py
"""
import pandas as pd, numpy as np, itertools, time, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import roc_auc_score, log_loss
OUT = 'output/03_compare_models/'
r = pd.read_parquet('data/clean/reviews_clean.parquet')
r = r[r.final_test == 0].reset_index(drop=True)
y = r.neg.to_numpy(); folds = list(GroupKFold(5).split(r, y, r.product_id))
k = int(round(0.10 * len(r)))

def score(p):
    top = np.argsort(-p)[:k]
    return dict(auc=roc_auc_score(y, p), logloss=log_loss(y, np.clip(p, 1e-6, 1-1e-6)), recall_top10=y[top].sum()/y.sum())

classifiers = {f'logit C={C}' + (' balanced' if cw else ''): (lambda C=C, cw=cw: LogisticRegression(C=C, class_weight='balanced' if cw else None, solver='liblinear', max_iter=3000))
               for C in [0.3, 1, 3, 10] for cw in [False, True]}
classifiers['naive Bayes'] = lambda: ComplementNB(alpha=0.5)

rows = []; t0 = time.time()
for ngram, min_df in itertools.product([(1,1), (1,2), (1,3)], [2, 5, 10]):
    P = {name: np.zeros(len(r)) for name in classifiers}
    for trn, tst in folds:
        v = TfidfVectorizer(ngram_range=ngram, min_df=min_df, max_df=0.9, sublinear_tf=True, strip_accents='unicode')
        A = v.fit_transform(r.text.iloc[trn]); B = v.transform(r.text.iloc[tst])
        for name, make in classifiers.items():
            m = make().fit(A, y[trn]); P[name][tst] = m.predict_proba(B)[:, 1]
    for name in classifiers:
        rows.append(dict(words=f'{ngram[0]}-{ngram[1]} grams', min_df=min_df, classifier=name, **score(P[name])))
    print(f'{ngram} min_df={min_df} done ({time.time()-t0:.0f}s)', flush=True)

G = pd.DataFrame(rows).round(4).sort_values('recall_top10', ascending=False)
G.to_csv(OUT + 'tuning_grid.csv', index=False)
print('\nTOP 12 SETTINGS (by recall at 10%)'); print(G.head(12).to_string(index=False))
print('\nBASELINE USED SO FAR (1-2 grams, min_df 5, logit C=1):')
print(G[(G.words=='1-2 grams') & (G.min_df==5) & (G.classifier=='logit C=1')].to_string(index=False))
print('\nBEST OF EACH CLASSIFIER'); print(G.groupby('classifier').head(1).sort_values('recall_top10', ascending=False).to_string(index=False))
