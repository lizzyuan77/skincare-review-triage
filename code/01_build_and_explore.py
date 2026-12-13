"""Build a clean review-level table from soma-skincare-qa and print an exploration.
Run from the repository root:  python3 code/01_build_and_explore.py"""
import pandas as pd, numpy as np, re, ast
pd.set_option('display.width', 250)
tr = pd.read_parquet('data/raw/train.parquet'); te = pd.read_parquet('data/raw/test.parquet')
tr['hf_split'] = 'train'; te['hf_split'] = 'test'
d = pd.concat([tr, te], ignore_index=True)

def answer(m):
    try: return m[1]['content']
    except Exception: return ''
d['answer'] = d.messages.apply(answer)

# ---- products: parse category, price, overall rating, review count, ingredients
p = d[d.data_type=='product'].copy()
def grab(pat, s):
    m = re.search(pat, s); return m.group(1).strip() if m else None
p['category'] = p.answer.apply(lambda s: grab(r'\*\*Category:\*\*\s*(.+)', s))
p['price'] = pd.to_numeric(p.answer.apply(lambda s: grab(r'\*\*Price:\*\*\s*\$?([\d.,]+)', s)).str.replace(',', ''), errors='coerce')
p['prod_rating'] = pd.to_numeric(p.answer.apply(lambda s: grab(r'\*\*Overall Rating:\*\*\s*([\d.]+)', s)), errors='coerce')
p['prod_n_reviews'] = pd.to_numeric(p.answer.apply(lambda s: grab(r'\(([\d.]+) reviews\)', s)), errors='coerce')
p['ingredients'] = p.answer.apply(lambda s: grab(r'\*\*Ingredients:\*\*\s*(.+)', s))
p['cat1'] = p.category.str.split(' > ').str[0]; p['cat2'] = p.category.str.split(' > ').str[1]; p['cat3'] = p.category.str.split(' > ').str[2]
p = p.drop_duplicates('product_id')
prod = p[['product_id','category','cat1','cat2','cat3','price','prod_rating','prod_n_reviews','ingredients']]

# ---- reviews
r = d[d.data_type=='consumer review'][['product_id','product_name','brand','rating','text','hf_split']].copy()
def fix(s):
    try: return s.encode('cp1252').decode('utf8')
    except Exception: return s
r['text_raw'] = r.text
r['text'] = r.text.apply(fix)
r['enc_fixed'] = (r.text != r.text_raw).astype(int)
n0 = len(r); r = r.drop_duplicates(['product_id','text']); ndup = n0-len(r)
r['neg'] = (r.rating <= 2).astype(int)
r['n_chars'] = r.text.str.len(); r['n_words'] = r.text.str.split().str.len()
t = r.text.str.lower()
r['free_sample'] = t.str.contains(r'free|sample|complimentary|gifted|influenster|topbox|in exchange|received this|#?sponsored').astype(int)
r['mentions_skin_type'] = t.str.contains(r'\b(?:dry|oily|combination|combo|sensitive|acne[- ]prone|mature)\b').astype(int)
r['mentions_reaction'] = t.str.contains(r'break ?out|broke (?:me )?out|rash|irritat|burn|itch|red(?:ness)?\b|allerg|sting').astype(int)
r['mentions_price'] = t.str.contains(r'price|expensive|pricey|worth|money|cheap').astype(int)
r['mentions_return'] = t.str.contains(r'return|refund|waste').astype(int)
r = r.merge(prod, on='product_id', how='left')
r.to_parquet('data/clean/reviews_clean.parquet', index=False); prod.to_csv('data/clean/products.csv', index=False)

print('REVIEWS', n0, 'after dropping', ndup, 'duplicate product+text pairs:', len(r))
print('products', len(prod), '| reviews matched to a product row:', round(r.category.notna().mean()*100,1), '%')
print('encoding repaired in', r.enc_fixed.sum(), 'reviews')
print('\nRATING DISTRIBUTION'); print(r.rating.value_counts().sort_index().to_string()); print('negative (1-2 stars) share:', round(r.neg.mean()*100,1), '%')
print('\nHF split:', r.hf_split.value_counts().to_dict(), '| products in both HF splits:', len(set(r[r.hf_split=='train'].product_id)&set(r[r.hf_split=='test'].product_id)))
print('\nBRANDS: n =', r.brand.nunique()); print(r.brand.value_counts().head(12).to_string())
print('\nPRODUCTS reviewed:', r.product_id.nunique()); vc = r.product_id.value_counts(); print('reviews per product: median', vc.median(), 'max', vc.max(), '| top 10 products hold', round(vc.head(10).sum()/len(r)*100,1),'% of reviews')
print('\nCATEGORY (level 1-2)'); print(r.groupby(['cat1','cat2']).agg(n=('neg','size'), neg_pct=('neg','mean')).sort_values('n', ascending=False).head(15).assign(neg_pct=lambda x:(x.neg_pct*100).round(1)).to_string())
print('\nTEXT LENGTH chars:', r.n_chars.describe().round(0).to_dict()); print('words:', r.n_words.describe().round(0).to_dict())
print('\nPRICE:', r.price.describe().round(1).to_dict())
r['price_band'] = pd.qcut(r.price, 4, labels=['Q1 low','Q2','Q3','Q4 high'])
print(r.groupby('price_band', observed=True).agg(n=('neg','size'), lo=('price','min'), hi=('price','max'), neg_pct=('neg','mean')).assign(neg_pct=lambda x:(x.neg_pct*100).round(1)).to_string())
print('\nNEGATIVE SHARE BY FLAG')
for c in ['free_sample','mentions_skin_type','mentions_reaction','mentions_price','mentions_return']:
    g = r.groupby(c).neg.agg(['size','mean']); print(f'{c:20s} share flagged {r[c].mean()*100:5.1f}% | neg rate if 0: {g.loc[0,"mean"]*100:5.1f}% | if 1: {g.loc[1,"mean"]*100:5.1f}%')
print('\nLENGTH vs negative'); r['len_q'] = pd.qcut(r.n_chars, 4, labels=['short','2','3','long']); print(r.groupby('len_q', observed=True).neg.mean().round(3).to_string())
print('\nSAMPLE NEGATIVE REVIEWS'); 
for s in r[r.neg==1].sample(5, random_state=1).itertuples(): print('-', s.brand, '|', s.rating, '|', s.text[:220])
