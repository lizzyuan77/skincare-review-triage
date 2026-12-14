"""Step 6: decision analysis and sensitivity on the 13 held-out products.
Run from the repository root:  python code/06_decision_sensitivity.py
Dollar values are ASSUMPTIONS (from Hanfei's proposal); the data contain no costs."""
import numpy as np, pandas as pd
from pathlib import Path

OUT = Path("output/06_decision"); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)
te = pd.read_csv("output/04_verify_model/test_predictions.csv")
y = te["neg"].to_numpy(); p = te["p_hat"].to_numpy(); d = te["dict_count"].to_numpy()
prod = te["product_id"].to_numpy()

BASE = dict(cap=0.10, c=6.0, f=2.0, V=50.0)
RULES = ["Random 10%", "Dictionary top 10%", "Model top 10%", "Model above break-even (up to cap)"]

def select(rule, p, d, cap, c, f, V, r):
    n = len(p); k = int(np.floor(cap * n)); sel = np.zeros(n, bool)
    tie = r.random(n)
    if rule == RULES[0]:
        sel[r.permutation(n)[:k]] = True
    elif rule == RULES[1]:
        o = np.lexsort((tie, -d)); o = o[d[o] > 0]; sel[o[:k]] = True
    elif rule == RULES[2]:
        o = np.lexsort((tie, -p)); sel[o[:k]] = True
    else:
        tau = (c + f) / (V + f); o = np.lexsort((tie, -p)); o = o[p[o] > tau]; sel[o[:k]] = True
    return sel

def value(sel, y, c, f, V):
    a = sel.sum(); tp = (sel & (y == 1)).sum(); fp = a - tp
    return a, tp, V * tp - c * a - f * fp

def evaluate(idx, cap, c, f, V, r, reps=1):
    rows = []
    for rule in RULES:
        nets = []
        for _ in range(reps):
            s = select(rule, p[idx], d[idx], cap, c, f, V, r)
            a, tp, net = value(s, y[idx], c, f, V); nets.append(net)
        rows.append((rule, a, tp, np.mean(nets)))
    return rows

allidx = np.arange(len(y)); n = len(y)
# ---- main table (random rule averaged over 200 draws) ----
main = []
for rule, a, tp, net in evaluate(allidx, **{k: BASE[k] for k in ("cap","c","f","V")}, r=rng, reps=200):
    main.append(dict(rule=rule, answered=a, negatives_found=tp, share_of_negatives=tp / y.sum(),
                     precision=tp / max(a, 1), net=net, net_per_1000=1000 * net / n))
main = pd.DataFrame(main)

# ---- cluster bootstrap over products ----
prods = np.unique(prod); idx_by = {q: np.where(prod == q)[0] for q in prods}
B = 1000; boot = np.zeros((B, len(RULES)))
for b in range(B):
    ids = rng.choice(prods, len(prods), replace=True)
    idx = np.concatenate([idx_by[q] for q in ids])
    boot[b] = [1000 * r_[3] / len(idx) for r_ in evaluate(idx, **{k: BASE[k] for k in ("cap","c","f","V")}, r=rng, reps=1)]
main["ci_lo"] = np.percentile(boot, 2.5, axis=0); main["ci_hi"] = np.percentile(boot, 97.5, axis=0)
main.to_csv(OUT / "decision_rules.csv", index=False)
diff = boot[:, 2] - boot[:, 1]
pd.DataFrame([dict(comparison="Model top 10% minus dictionary top 10%", estimate=main.net_per_1000[2]-main.net_per_1000[1],
                   lo=np.percentile(diff,2.5), hi=np.percentile(diff,97.5))]).to_csv(OUT / "decision_difference.csv", index=False)

# ---- sensitivity grid: V x c x capacity ----
grid = []
for V in (25, 50, 75, 100):
    for c in (3, 6, 10):
        for cap in (0.05, 0.10, 0.20):
            for rule, a, tp, net in evaluate(allidx, cap, c, BASE["f"], V, rng, reps=50):
                grid.append(dict(V=V, c=c, capacity=cap, rule=rule, net_per_1000=1000 * net / n))
grid = pd.DataFrame(grid); grid.to_csv(OUT / "sensitivity_grid.csv", index=False)
best = grid.loc[grid.groupby(["V","c","capacity"])["net_per_1000"].idxmax()]
best.to_csv(OUT / "sensitivity_best_rule.csv", index=False)

# ---- break-even: the smallest V for which each rule has non-negative net value (c=6, f=2, cap=10%) ----
be = []
for rule in RULES:
    prev = None
    for V in np.arange(5, 201, 1.0):
        net = [r_[3] for r_ in evaluate(allidx, BASE["cap"], BASE["c"], BASE["f"], V, rng, reps=50 if rule == RULES[0] else 1) if r_[0] == rule][0]
        if net >= 0: prev = V; break
    be.append(dict(rule=rule, breakeven_V=prev))
pd.DataFrame(be).to_csv(OUT / "breakeven_V.csv", index=False)
# same for the model across capacities
be2 = []
for cap in (0.05, 0.10, 0.20, 0.30):
    for V in np.arange(5, 201, 1.0):
        net = [r_[3] for r_ in evaluate(allidx, cap, BASE["c"], BASE["f"], V, rng) if r_[0] == RULES[2]][0]
        if net >= 0: be2.append(dict(capacity=cap, breakeven_V=V)); break
pd.DataFrame(be2).to_csv(OUT / "breakeven_V_by_capacity.csv", index=False)

# ---- label sensitivity: base rate on the test products (negatives are 8.7% of reviews) ----
print(main.round(3).to_string(index=False)); print(pd.DataFrame(be)); print(pd.DataFrame(be2))
print(best.groupby("rule").size())
print("break-even p =", (BASE["c"]+BASE["f"])/(BASE["V"]+BASE["f"]), "| share with p>tau:", (p > (BASE["c"]+BASE["f"])/(BASE["V"]+BASE["f"])).mean())

# ---- figure: net value per 1,000 reviews as the assumed recovered value V changes (c=6, f=2, cap=10%) ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Vs = np.arange(10, 151, 5); fig, ax = plt.subplots(figsize=(6.4, 3.6))
for rule in RULES[:3]:
    ys = [1000 * [r_[3] for r_ in evaluate(allidx, BASE["cap"], BASE["c"], BASE["f"], V, rng, reps=30 if rule == RULES[0] else 1) if r_[0] == rule][0] / n for V in Vs]
    ax.plot(Vs, ys, label=rule)
ax.axhline(0, color="k", lw=0.6); ax.axvline(BASE["V"], ls=":", color="grey")
ax.set_xlabel("Assumed value recovered per unhappy customer helped, V ($)"); ax.set_ylabel("Net value per 1,000 reviews ($)")
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(OUT / "net_value_vs_V.png", dpi=150)
