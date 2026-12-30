"""Pooled AUC, AUC gap to random CV and calibration by validation scheme (region bootstrap, 2,000 draws, models fixed)."""
from rev_common import *
P = pd.read_parquet(OUT / "r01_predictions.parquet"); B = 2000; rows = []
sm = pd.read_parquet(D / "small_frame_anchor.parquet", columns=["PWSID", "cell"]); n = sm.merge(P[["PWSID"]].drop_duplicates()).groupby("cell").size(); W = sm.set_index("PWSID").cell.map(sm.groupby("cell").size() / n)
def fast_auc(y, p, w):
    o = np.argsort(p, kind="mergesort"); y, p, w = y[o], p[o], w[o]; _, inv = np.unique(p, return_inverse=True)
    pos = np.bincount(inv, w * y); neg = np.bincount(inv, w * (1 - y)); c = np.cumsum(neg) - neg / 2
    return (pos * c).sum() / max(pos.sum() * neg.sum(), 1e-12)
for grp, sel in [("larger", P.size_cat.ne("small")), ("small", P.size_cat.eq("small"))]:
    Q = P[sel]; rng = np.random.default_rng(7); regs = np.arange(1, 11); draws = np.array([np.bincount(rng.integers(0, 10, 10), minlength=10) for _ in range(B)]); base = {}
    for sch in ["random", "state", "grid-1", "grid-2", "grid-4", "EPA region"]:
        S = Q[Q.scheme.eq(sch)]; pts = []; bs = []; cal = []
        for r, g in S.groupby("rep"):
            g = g.sort_values("PWSID"); y = g.y_mcl.to_numpy(float); p = g.p.to_numpy(); reg = g.EPA_REGION.astype(int).to_numpy() - 1
            pts.append(auc(y, p)); bs.append([fast_auc(y, p, d[reg].astype(float)) for d in draws]); cal.append({**calib(y, p), "pbar": p.mean(), "obs": y.mean(), "has50": g.has50.mean()})
            if grp == "small": c = calib(y, p, W.reindex(g.PWSID).to_numpy(float)); cal[-1].update(w_citl=c["citl"], w_slope=c["slope"])
        b = np.mean(bs, 0); base.setdefault("pt", np.mean(pts)); base.setdefault("bs", b); gap = b - base["bs"]
        rows.append(dict(target=grp, scheme=sch, repeats=len(pts), n=len(S) // len(pts), auc=np.mean(pts), auc_min=min(pts), auc_max=max(pts), lo=np.quantile(b, .025), hi=np.quantile(b, .975),
             gap=np.mean(pts) - base["pt"], gap_lo=np.quantile(gap, .025), gap_hi=np.quantile(gap, .975), **pd.DataFrame(cal).mean().to_dict()))
R = pd.DataFrame(rows); R.to_csv(OUT / "r01_spatial_cv.csv", index=False); pd.set_option("display.width", 250, "display.max_columns", 40); print(R.round(3).to_string())
