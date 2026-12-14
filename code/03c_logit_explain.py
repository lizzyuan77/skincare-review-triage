"""Step 3c. An interpretable logit: which review and product features go with a negative review?

The TF-IDF model predicts best but has 30,000+ word coefficients. This logit uses a few named
variables so each coefficient can be read and tested. Standard errors are clustered by product,
because the product variables take only one value per product (51 training products).
Training products only (final_test == 0).
Input:  data/clean/reviews_clean.parquet
Output: output/03_compare_models/logit_results.csv, logit_summary.txt
Run from the repository root:  python code/03c_logit_explain.py
"""
import pandas as pd, numpy as np, statsmodels.formula.api as smf, warnings; warnings.filterwarnings('ignore')
OUT = 'output/03_compare_models/'
r = pd.read_parquet('data/clean/reviews_clean.parquet')
r = r[r.final_test == 0].reset_index(drop=True)

NEG = ['disappoint','return','refund','waste','terrible','awful','horrible','worst','hate','broke out','break out','breakout',
       'rash','irritat','burn','itch','allerg','sting','dried out','drying','greasy','sticky','smell','oxidiz','cakey','patchy',
       'flak','smudge','smear','not worth','not work',"didn't work","doesn't work",'did not work','does not work','no difference',
       'not impressed','would not','will not','never again','not buy','not repurchase','unfortunately','gimmick','fake','broken','leak']
t = r.text.str.lower()
r['dict_count'] = t.apply(lambda s: sum(s.count(w) for w in NEG))
r['log_length'] = np.log(r.n_chars)
r['log_price'] = np.log(r.price)
r['makeup'] = (r.cat1 == 'Makeup').astype(int)

models = {
 '(1) Review text only': 'neg ~ dict_count + free_sample + mentions_reaction + mentions_price + mentions_return + mentions_skin_type + log_length',
 '(2) + product': 'neg ~ dict_count + free_sample + mentions_reaction + mentions_price + mentions_return + mentions_skin_type + log_length'
                  ' + log_price + makeup + n_risky_ingredients + has_spf + hl_fragrance_free + hl_oil_free',
}
log = open(OUT + 'logit_summary.txt', 'w'); rows = []
for name, f in models.items():
    m = smf.logit(f, data=r).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(r.product_id)[0]})
    me = m.get_margeff(at='overall').summary_frame()   # average marginal effect, in probability points
    for v in m.params.index:
        rows.append(dict(model=name, variable=v, coef=m.params[v], odds_ratio=np.exp(m.params[v]), se_cluster=m.bse[v], p_value=m.pvalues[v],
                         marginal_effect_pp=me.loc[v, 'dy/dx']*100 if v in me.index else np.nan))
    print(f'===== {name}   N = {int(m.nobs)} reviews, {r.product_id.nunique()} product clusters, pseudo R2 = {m.prsquared:.3f}', file=log)
    print(m.summary(), file=log); print(file=log)
log.close()
R = pd.DataFrame(rows).round(4); R.to_csv(OUT + 'logit_results.csv', index=False)
show = R[R.variable != 'Intercept'].copy()
show['sig'] = np.where(show.p_value < .01, '***', np.where(show.p_value < .05, '**', np.where(show.p_value < .1, '*', '')))
print(show[['model','variable','odds_ratio','marginal_effect_pp','se_cluster','p_value','sig']].to_string(index=False))
