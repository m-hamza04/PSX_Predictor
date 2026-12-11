"""verify_dataset.py  --  independent re-check of a make_dataset.py CSV.
Usage: python verify_dataset.py data/features/FATIMA.csv
Recomputes every derived column with plain formulas and compares row by row.
Dates are read as M/D/YYYY (Google Sheets export). If your CSV has ISO dates (2016-12-05), change the format string below.
"""
import numpy as np, pandas as pd, sys
from scipy.optimize import minimize_scalar
P = sys.argv[1]
EXPECTED = ["date","symbol","open","high","low","close","volume","is_anomaly","ldcp","change_pct","ret_1d","ret_5d",
 "sma20_ratio","vol_10d","gap_pct","vol_ratio","rsi_14","close_pos","mkt_ret","target","next_ret",
 "target_5d","next_ret_5d","target_10d","next_ret_10d"]
df = pd.read_csv(P)
print("columns exact & ordered:", list(df.columns)==EXPECTED, "| shape:", df.shape)
df["date"] = pd.to_datetime(df["date"], format="mixed")
print("dates strictly increasing:", df["date"].is_monotonic_increasing and df["date"].is_unique,
      "|", df["date"].min().date(), "->", df["date"].max().date())
print("symbols:", df["symbol"].unique().tolist(), "| is_anomaly TRUE:", int(df["is_anomaly"].astype(str).str.upper().eq("TRUE").sum()))
nn = df.isna().sum(); print("NaN counts (non-zero):", nn[nn>0].to_dict())
c,o,h,l,v = [df[x].to_numpy(float) for x in ["close","open","high","low","volume"]]
N=len(df); res=[]
def chk(name, got, exp, tol, mask=None):
    got=np.asarray(got,float); exp=np.asarray(exp,float)
    m = ~np.isnan(exp) & ~np.isnan(got)
    if mask is not None: m &= mask
    err = np.abs(got-exp)[m]; bad = int((err>tol).sum())
    res.append((name, int(m.sum()), err.max() if len(err) else np.nan, bad))
tol=1e-7   # allows for rounding when a CSV is exported from Google Sheets/Excel
idx=np.arange(N)
# 1 ldcp
exp=np.full(N,np.nan); exp[1:]=c[:-1]; chk("ldcp = previous row's close (rows 2..N)", df["ldcp"], exp, 1e-9)
# 2 change_pct & ret_1d
chk("change_pct = (C-ldcp)/ldcp*100", df["change_pct"], (c-df["ldcp"])/df["ldcp"]*100, 1e-6)
chk("ret_1d = C/ldcp - 1", df["ret_1d"], c/df["ldcp"]-1, tol)
chk("change_pct = ret_1d*100", df["change_pct"], df["ret_1d"]*100, 1e-5)
# 3 ret_5d
exp=np.full(N,np.nan); exp[5:]=c[5:]/c[:-5]-1; chk("ret_5d = C/C(-5) - 1 (rows 7..N)", df["ret_5d"], exp, tol)
# 4 sma20_ratio
ma=pd.Series(c).rolling(20).mean().to_numpy(); chk("sma20_ratio = C/mean(last 20 C) (rows 21..N)", df["sma20_ratio"], c/ma, tol)
# 5 vol_10d : std (n-1) of ret_1d column
sd=df["ret_1d"].rolling(10).std().to_numpy(); chk("vol_10d = sample std of last 10 ret_1d (rows 11..N)", df["vol_10d"], sd, tol)
# 6 gap_pct
chk("gap_pct = O/ldcp - 1", df["gap_pct"], o/df["ldcp"]-1, tol)
# 7 vol_ratio
vm=pd.Series(v).rolling(20).mean().to_numpy(); chk("vol_ratio = V/mean(last 20 V) (rows 21..N)", df["vol_ratio"], v/vm, tol)
# 8 close_pos
rng_=h-l; cp=np.where(rng_>0,(c-l)/np.where(rng_>0,rng_,1),0.5); chk("close_pos = (C-L)/(H-L), 0.5 if H=L", df["close_pos"], cp, tol)
print("days with H=L:", int((rng_==0).sum()))
# 9 next_ret
exp=np.full(N,np.nan); exp[:-1]=c[1:]/c[:-1]-1; chk("next_ret = C(+1)/C - 1", df["next_ret"], exp, tol)
print("last row next_ret & target blank:", pd.isna(df["next_ret"].iloc[-1]) and pd.isna(df["target"].iloc[-1]))
# 10 target
nr=df["next_ret"].to_numpy(float)
exp_t=np.where(nr>0.003,"UP",np.where(nr<-0.003,"DOWN","NO_CHANGE"))
exp_t[np.isnan(nr)]=""
got_t=df["target"].fillna("").to_numpy(str)
bad_t=int((exp_t!=got_t).sum()); res.append(("target rule (UP / DOWN / NO_CHANGE, +-0.003)", N, 0.0, bad_t))
# 10b longer-horizon labels (5d, 10d): close h rows ahead vs today, dead zone = 0.003*sqrt(h)
for hz in (5, 10):
    if f"next_ret_{hz}d" not in df.columns: continue
    exp=np.full(N,np.nan); exp[:-hz]=c[hz:]/c[:-hz]-1
    chk(f"next_ret_{hz}d = C(+{hz})/C - 1", df[f"next_ret_{hz}d"], exp, tol)
    zone=0.003*np.sqrt(hz); nrh=df[f"next_ret_{hz}d"].to_numpy(float)
    et=np.where(nrh>zone,"UP",np.where(nrh<-zone,"DOWN","NO_CHANGE")); et[np.isnan(nrh)]=""
    gt=df[f"target_{hz}d"].fillna("").to_numpy(str)
    res.append((f"target_{hz}d rule (UP / DOWN / NO_CHANGE, +-{zone:.4f})", N, 0.0, int((et!=gt).sum())))
    tail_blank=bool(df[f"next_ret_{hz}d"].iloc[-hz:].isna().all() and df[f"target_{hz}d"].iloc[-hz:].isna().all())
    print(f"last {hz} rows of next_ret_{hz}d and target_{hz}d blank:", tail_blank,
          "| blanks anywhere else:", int(df[f"target_{hz}d"].iloc[:-hz].isna().sum()))
# 11 RSI: fit unknown start scale, then predict the whole series with Wilder recursion
rsi=df["rsi_14"].to_numpy(float); RS=rsi/(100-rsi)
gain=np.maximum(np.diff(c,prepend=df["ldcp"].iloc[0]),0); loss=np.maximum(-np.diff(c,prepend=df["ldcp"].iloc[0]),0)
def pred(s):
    G=s*RS[0]; L=s; out=[rsi[0]]
    for t in range(1,N):
        G=(13*G+gain[t])/14; L=(13*L+loss[t])/14
        out.append(100-100/(1+G/L) if L>0 else 100.0)
    return np.array(out)
f=lambda ls: np.sum((pred(np.exp(ls))[1:60]-rsi[1:60])**2)
r=minimize_scalar(f,bounds=(-12,6),method="bounded",options={"xatol":1e-12}); s=np.exp(r.x)
p=pred(s); chk("rsi_14 = Wilder(13/14) recursion (start fitted on rows 2-60)", p, rsi, 5e-6)
chk("  ...same, rows 61..N only (out-of-sample)", p, rsi, 5e-6, mask=idx>=60)
print("  rsi range:", rsi.min().round(2), "-", rsi.max().round(2), "| fitted start AvgLoss:", round(s,5))
print()
print(f"{'check':64s}{'rows':>6s}{'max abs err':>14s}{'bad rows':>9s}")
for n,k,e,b in res: print(f"{n:64s}{k:>6d}{e:>14.2e}{b:>9d}")
print("\nALL CALC CHECKS PASS" if all(b==0 for *_,b in res) else "\nSOME CHECKS FAILED")
# ---------- data-quality & market-return sanity ----------
print("\n--- data quality ---")
bad_ohlc=int(((h<l)|(c>h)|(c<l)|(o>h)|(o<l)).sum()); print("bad OHLC rows:",bad_ohlc,"| zero-volume rows:",int((v==0).sum()))
gaps=df["date"].diff().dt.days; print("calendar gaps > 5 days:", int((gaps>5).sum()), "| largest gap:", int(gaps.max()), "days")
print(df.loc[gaps>7,["date"]].assign(gap=gaps[gaps>7]).to_string(index=False) if (gaps>7).any() else "no gaps >7 days")
big=df.loc[df["ret_1d"].abs()>0.075,["date","close","ldcp","ret_1d"]]; print("moves beyond +-7.5%:", len(big)); print(big.to_string(index=False))
print("target balance:", df["target"].fillna("blank (no tomorrow)").value_counts().to_dict(), "| UP+DOWN (trainable):", int(df["target"].isin(["UP","DOWN"]).sum()))
print("\n--- mkt_ret (cannot be recomputed without KSE100 file; indirect checks) ---")
m=df["mkt_ret"]; print("NaN:",int(m.isna().sum()),"| mean %.5f std %.4f min %.4f max %.4f"%(m.mean(),m.std(),m.min(),m.max()))
for lag in (-2,-1,0,1,2):
    print(f"corr(stock ret_1d(t), mkt_ret(t{lag:+d})) = {df['ret_1d'].corr(m.shift(lag)):.3f}")
print("rows with |mkt_ret|>5%:"); print(df.loc[m.abs()>0.05,["date","mkt_ret","ret_1d"]].to_string(index=False))
print("\n--- leakage sniff: corr of each feature with next_ret (should be ~0) ---")
feats=["ret_1d","ret_5d","sma20_ratio","vol_10d","gap_pct","vol_ratio","rsi_14","close_pos","mkt_ret"]
print({k: round(df[k].corr(df["next_ret"]),3) for k in feats})
