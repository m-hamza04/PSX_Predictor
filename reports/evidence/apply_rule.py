import pandas as pd, numpy as np
r = pd.read_csv("compare_test_results.csv")
print("rows", len(r))
# 1) same-test-rows check
k = r.pivot_table(index=["symbol","horizon","kind"], columns="approach", values="key", aggfunc="first")
k = r.groupby(["symbol","horizon","kind","approach"])["key"].nunique()
assert (k == 1).all()
kk = r.drop_duplicates(["symbol","horizon","kind","approach"]).pivot(index=["symbol","horizon","kind"], columns="approach", values="key")
print("same test rows per stock/horizon/kind:", bool((kk["pooled"] == kk["per_stock"]).all()), "| groups checked:", len(kk))
nm = {"logreg":"LogReg","rf":"RandForest","xgb":"XGBoost","svm":"SVM","majority":"majority"}
print("\n=== CLASSIFIERS: test log loss, mean over 20 stocks (lower = better) ===")
c = r[r.kind=="clf"]
for h in (1,5,10):
    print(f"\n-- horizon {h} day --")
    print(f"{'model':<11}{'per_stock':>10}{'pooled':>9}{'diff':>8}{'pooled better on':>18}   verdict")
    for n in ["logreg","rf","xgb","svm"]:
        p = c[(c.horizon==h)&(c.name==n)].pivot(index="symbol", columns="approach", values="log_loss")
        ms, mp = p["per_stock"].mean(), p["pooled"].mean()
        wins = int((p["pooled"] < p["per_stock"]).sum())
        v = "POOLED wins" if (mp < ms and wins >= 12) else ("PER_STOCK wins" if (ms < mp and (20-wins) >= 12) else "TIE")
        print(f"{nm[n]:<11}{ms:>10.4f}{mp:>9.4f}{mp-ms:>+8.4f}{wins:>14}/20   {v}")
    # aggregate: mean of the 4 algorithms per stock
    a = c[(c.horizon==h)&(c.name.isin(["logreg","rf","xgb","svm"]))].groupby(["symbol","approach"])["log_loss"].mean().unstack()
    ms, mp = a["per_stock"].mean(), a["pooled"].mean(); wins = int((a["pooled"]<a["per_stock"]).sum())
    v = "POOLED wins" if (mp < ms and wins >= 12) else ("PER_STOCK wins" if (ms < mp and (20-wins) >= 12) else "TIE")
    print(f"{'avg of 4':<11}{ms:>10.4f}{mp:>9.4f}{mp-ms:>+8.4f}{wins:>14}/20   {v}")
    b = c[(c.horizon==h)&(c.name=='majority')].pivot(index="symbol", columns="approach", values="log_loss")
    print(f"{'majority':<11}{b['per_stock'].mean():>10.4f}{b['pooled'].mean():>9.4f}   (baseline; per_stock uses own-stock UP share, pooled uses all-stock share)")
print("\n=== other metrics, mean over 20 stocks (AUC / accuracy) ===")
for h in (1,5,10):
    for n in ["logreg","rf","xgb","svm","majority"]:
        s = c[(c.horizon==h)&(c.name==n)].groupby("approach")[["auc","acc"]].mean()
        print(f"h={h:<2} {nm[n]:<11} per_stock AUC {s.loc['per_stock','auc']:.3f} acc {s.loc['per_stock','acc']:.3f} | pooled AUC {s.loc['pooled','auc']:.3f} acc {s.loc['pooled','acc']:.3f}")
print("\n=== PRICE RANGE: mean test coverage (target 80%) ===")
g = r[r.kind=="range"]
for h in (1,5,10):
    print(f"\n-- horizon {h} day --")
    for name in ("qgb","vol"):
        p = g[(g.horizon==h)&(g.name==name)].pivot(index="symbol", columns="approach", values="coverage")
        w = g[(g.horizon==h)&(g.name==name)].pivot(index="symbol", columns="approach", values="width")
        ds, dp = (p["per_stock"]-0.8).abs(), (p["pooled"]-0.8).abs()
        wins = int((dp < ds).sum())
        cs, cp = p["per_stock"].mean(), p["pooled"].mean()
        closer_pooled = abs(cp-0.8) < abs(cs-0.8)
        v = "POOLED wins" if (closer_pooled and wins>=12) else ("PER_STOCK wins" if ((not closer_pooled) and (20-wins)>=12) else "TIE")
        print(f"{name:<4} coverage per_stock {cs:.3f} pooled {cp:.3f} | width per_stock {w['per_stock'].mean()*100:.2f}pp pooled {w['pooled'].mean()*100:.2f}pp | pooled closer on {wins}/20 -> {v}")
