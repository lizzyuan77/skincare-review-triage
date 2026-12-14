"""Step 1. Build the clean review table from the raw Hugging Face files.

Input:  data/raw/train.parquet, data/raw/test.parquet
Output: data/clean/reviews_clean.parquet  (one row per review, with its product's details joined on product_id)
        data/clean/products.csv           (one row per product)
        data/clean/ingredients.csv        (one row per ingredient: function and safety rating)
        data/clean/train_test_split.csv   (the 64 reviewed products and whether each is held out)
Run from the repository root:  python code/01_clean_data.py
"""
import pandas as pd, re

tr = pd.read_parquet('data/raw/train.parquet'); te = pd.read_parquet('data/raw/test.parquet')
tr['hf_split'] = 'train'; te['hf_split'] = 'test'
d = pd.concat([tr, te], ignore_index=True)

def answer(m):
    try: return m[1]['content']
    except Exception: return ''
d['answer'] = d.messages.apply(answer)

# ---- products: category, price, overall rating, review count and ingredients are written in the answer text
p = d[d.data_type == 'product'].copy()
def grab(pat, s):
    m = re.search(pat, s); return m.group(1).strip() if m else None
p['category'] = p.answer.apply(lambda s: grab(r'\*\*Category:\*\*\s*(.+)', s))
p['price'] = pd.to_numeric(p.answer.apply(lambda s: grab(r'\*\*Price:\*\*\s*\$?([\d.,]+)', s)).str.replace(',', ''), errors='coerce')
p['prod_rating'] = pd.to_numeric(p.answer.apply(lambda s: grab(r'\*\*Overall Rating:\*\*\s*([\d.]+)', s)), errors='coerce')
p['prod_n_reviews'] = pd.to_numeric(p.answer.apply(lambda s: grab(r'\(([\d.]+) reviews\)', s)), errors='coerce')
p['ingredients'] = p.answer.apply(lambda s: grab(r'\*\*Ingredients:\*\*\s*(.+)', s))
p['cat1'] = p.category.str.split(' > ').str[0]; p['cat2'] = p.category.str.split(' > ').str[1]; p['cat3'] = p.category.str.split(' > ').str[2]
p['highlights'] = p.answer.apply(lambda s: grab(r'\*\*Highlights:\*\*\s*(.+)', s))
p = p.drop_duplicates('product_id')

# ---- ingredient rows: function and safety rating of 64 common ingredients (most common answer per ingredient)
ing = d[d.data_type == 'ingredient'].answer
ing = pd.DataFrame({'ingredient': ing.str.extract(r'The ingredient \*\*(.+?)\*\*')[0],
                    'function': ing.str.extract(r'used as a \*\*(.+?)\*\*')[0],
                    'safety': ing.str.extract(r'safety rating of \*\*(.+?)\*\*')[0]}).dropna(subset=['ingredient'])
ing = ing.groupby('ingredient').agg(lambda x: x.mode().iloc[0]).reset_index()
# how each ingredient is written on a label (lower case); a few need a shorter or alternative spelling
ALIAS = {'Parabens': 'paraben', 'Essential Oils': 'essential oil', 'Sodium Lauryl Sulfate (SLS)': 'sodium lauryl sulfate',
         'Sodium Laureth Sulfate (SLES)': 'sodium laureth sulfate', 'Shea Butter': 'shea', 'Aloe Vera': 'aloe',
         'Cucumber Extract': 'cucumis sativus', 'Green Tea Extract': 'camellia sinensis', 'Chamomile Extract': 'chamomil',
         'Licorice Root Extract': 'glycyrrhiza', 'Rose Water': 'rosa damascena', 'Peptides': 'peptide', 'Hydrolyzed Collagen': 'collagen'}
ing['label_text'] = [ALIAS.get(n, n.lower()) for n in ing.ingredient]
ing['risky'] = ing.safety.isin(['Moderate Risk', 'High Risk']).astype(int)

# ---- product-level variables built from the ingredient list and highlights
low = p.ingredients.fillna('').str.lower()
hl = p.highlights.fillna('').str.lower()
p['has_ingredient_list'] = p.ingredients.notna().astype(int)
p['n_ingredients'] = low.apply(lambda s: s.count(',') + 1 if s else 0)
matched = low.apply(lambda s: [x for x in ing.itertuples() if x.label_text in s])
p['n_known_ingredients'] = matched.apply(len)
p['n_risky_ingredients'] = matched.apply(lambda m: sum(x.risky for x in m))
for f in ['Preservative', 'Exfoliant', 'UV Filter', 'Fragrance', 'Surfactant']:
    p['n_' + f.lower().replace(' ', '_')] = matched.apply(lambda m, f=f: sum(x.function == f for x in m))
p['has_fragrance'] = low.str.contains(r'fragrance|parfum').astype(int)
p['has_drying_alcohol'] = low.str.contains(r'alcohol denat|sd alcohol').astype(int)
p['has_spf'] = (p.product_name.str.contains('SPF', case=False) | (p.n_uv_filter > 0)).astype(int)
p['n_highlights'] = p.highlights.fillna('').str.count("'") // 2
p['hl_fragrance_free'] = hl.str.contains('fragrance free').astype(int)
p['hl_oil_free'] = hl.str.contains('oil free').astype(int)
p['hl_for_sensitive'] = hl.str.contains('sensitive').astype(int)
pvars = ['has_ingredient_list','n_ingredients','n_known_ingredients','n_risky_ingredients','n_preservative','n_exfoliant',
         'n_uv_filter','n_fragrance','n_surfactant','has_fragrance','has_drying_alcohol','has_spf','n_highlights',
         'hl_fragrance_free','hl_oil_free','hl_for_sensitive']
prod = p[['product_id','category','cat1','cat2','cat3','price','prod_rating','prod_n_reviews','ingredients','highlights'] + pvars]

# ---- reviews
r = d[d.data_type == 'consumer review'][['product_id','product_name','brand','rating','text','hf_split']].copy()
def fix(s):  # repair text saved with the wrong encoding (e.g. "itâ€™s" -> "it's")
    try: return s.encode('cp1252').decode('utf8')
    except Exception: return s
r['text_raw'] = r.text
r['text'] = r.text.apply(fix)
r['enc_fixed'] = (r.text != r.text_raw).astype(int)
n0 = len(r); r = r.drop_duplicates(['product_id','text']); ndup = n0 - len(r)
r['neg'] = (r.rating <= 2).astype(int)                     # outcome: 1-2 stars
r['n_chars'] = r.text.str.len(); r['n_words'] = r.text.str.split().str.len()
t = r.text.str.lower()
r['free_sample'] = t.str.contains(r'free|sample|complimentary|gifted|influenster|topbox|in exchange|received this|#?sponsored').astype(int)
r['mentions_skin_type'] = t.str.contains(r'\b(?:dry|oily|combination|combo|sensitive|acne[- ]prone|mature)\b').astype(int)
r['mentions_reaction'] = t.str.contains(r'break ?out|broke (?:me )?out|rash|irritat|burn|itch|red(?:ness)?\b|allerg|sting').astype(int)
r['mentions_price'] = t.str.contains(r'price|expensive|pricey|worth|money|cheap').astype(int)
r['mentions_return'] = t.str.contains(r'return|refund|waste').astype(int)
r = r.merge(prod, on='product_id', how='left')

# ---- final test set: 13 of the 64 reviewed products (about 20%), set aside for step 4 only.
# Drawn once at random within each product type (makeup / skincare) with a fixed seed, so everyone gets the same split.
# Never use final_test == 1 rows to build, tune or choose a model.
import numpy as np
rng = np.random.default_rng(2026)
ptype = r.drop_duplicates('product_id').set_index('product_id').cat1.map(lambda c: 'Makeup' if c == 'Makeup' else 'Skincare')
test_ids = []
for g, n in [('Makeup', 3), ('Skincare', 10)]:  # in proportion to 14 makeup and 50 skincare products
    test_ids += list(rng.choice(sorted(ptype[ptype == g].index), n, replace=False))
r['final_test'] = r.product_id.isin(test_ids).astype(int)
(r.groupby(['product_id','product_name']).agg(final_test=('final_test','first'), reviews=('neg','size'), neg_share=('neg','mean'))
  .reset_index().sort_values(['final_test','reviews'], ascending=[False, False]).round(3)
  .to_csv('data/clean/train_test_split.csv', index=False))   # the split as a list of the 64 products

r.to_parquet('data/clean/reviews_clean.parquet', index=False); prod.to_csv('data/clean/products.csv', index=False)
ing.drop(columns='label_text').to_csv('data/clean/ingredients.csv', index=False)
print('Reviews:', n0, '-> dropped', ndup, 'duplicates ->', len(r), '| products:', len(prod),
      '| encoding repaired:', int(r.enc_fixed.sum()), '| negative share:', round(r.neg.mean()*100, 1), '%')

rp = r.drop_duplicates('product_id')
print('Joined to every review (shown for the', len(rp), 'reviewed products):')
print(rp[pvars].describe().T[['mean','min','max']].round(2).to_string())

t = r.groupby('final_test').agg(products=('product_id','nunique'), reviews=('neg','size'), neg_pct=('neg','mean'))
t['neg_pct'] = (t.neg_pct*100).round(1); print('\nFinal test split (1 = held out):'); print(t.to_string())
