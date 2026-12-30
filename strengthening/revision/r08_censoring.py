"""Censoring-aware sensitivity: substitution rules and multiple imputation from a left-censored random-intercept lognormal model."""
from rev_common import *
from scipy.stats import norm
from common import complete_schedule, LOC
L = np.log(4.0); M = 200; le = complete_schedule(); F = pd.read_parquet(D / "frame_systems.parquet", columns=["PWSID", "size_cat", "GW_SW_CODE"]); le = le.merge(F, on="PWSID", how="inner")
le["loc"] = le.groupby(LOC).ngroup(); g = np.where(le.size_cat.eq("small"), 0, np.where(le.size_cat.eq("medium"), 1, 2)); sw = le.sw.astype(int).to_numpy(); loc = le["loc"].to_numpy(); nl = loc.max() + 1
u, wt = np.polynomial.hermite_e.hermegauss(41); wt = wt / wt.sum(); Xd = np.c_[g == 0, g == 1, g == 2, sw].astype(float); rng = np.random.default_rng(1); imp = {}; fits = {}
for an in ["PFOA", "PFOS"]:
    v = le["v_" + an].to_numpy(float); obs = ~np.isnan(v); lx = np.where(obs, np.log(np.where(obs, v, 1)), L)
    def parts(t): mu = Xd @ t[:4]; tau, sg = np.exp(t[4]), np.exp(t[5]); z = (lx[:, None] - mu[:, None] - tau * u[None]) / sg; return np.where(obs[:, None], norm.logpdf(z) - t[5], norm.logcdf(z)), mu, tau, sg
    def nll(t):
        lp = parts(t)[0]; s = np.zeros((nl, len(u))); np.add.at(s, loc, lp); m = s.max(1, keepdims=True); return -np.sum(m[:, 0] + np.log((np.exp(s - m) * wt).sum(1)))
    r = minimize(nll, np.r_[-1., -1., -1., 0.3, .6, -.7], method="L-BFGS-B", options=dict(maxiter=60)); lp, mu, tau, sg = parts(r.x); s = np.zeros((nl, len(u))); np.add.at(s, loc, lp); w = np.exp(s - s.max(1, keepdims=True)) * wt; w /= w.sum(1, keepdims=True); cw = np.cumsum(w, 1)
    fits[an] = dict(zip(["mu_small", "mu_medium", "mu_large", "surface", "tau", "sigma"], [*r.x[:4], tau, sg])); fits[an]["detected"] = obs.mean(); draws = np.empty((M, len(v)))
    for k in range(M):
        b = tau * u[(cw < rng.random((nl, 1))).sum(1).clip(max=len(u) - 1)][loc]; m = mu + b; q = norm.cdf((L - m) / sg); x = np.exp(m + sg * norm.ppf(np.clip(rng.random(len(v)) * q, 1e-300, 1))); draws[k] = np.where(obs, v, np.minimum(x, 3.9999))
    imp[an] = draws
print(pd.DataFrame(fits).round(3).to_string())
S = pd.read_parquet(D / "small_frame_anchor.parquet"); lab = S.y_mcl.notna().to_numpy(); one = np.ones(len(S)); P = S.P.to_numpy(float); fz = S.f.to_numpy(); cls = le.groupby("PWSID").size_cat.first(); nloc = np.bincount(loc); pw = le.PWSID.to_numpy()
def system_y(a, b): ok = (np.bincount(loc, a) / nloc >= 4.05) | (np.bincount(loc, b) / nloc >= 4.05); return pd.Series(ok[loc].astype(int)).groupby(pw).max()
def est(ys): y = ys.reindex(S.PWSID).fillna(0).to_numpy(float); return [burden(y, fz, a, S.cell, lab) for a in (one, P)]
va, vb = [le["v_" + a].to_numpy(float) for a in ("PFOA", "PFOS")]; rows = []
for nm, c in [("zero (primary, EPA convention)", 0.), ("half reporting level", 2.), ("reporting level / sqrt 2", 4 / np.sqrt(2)), ("reporting level (upper bound)", 4.)]:
    ys = system_y(np.nan_to_num(va, nan=c), np.nan_to_num(vb, nan=c)); s, p = est(ys); k = ys.groupby(cls.reindex(ys.index)).agg(["sum", "size"]); rows.append(dict(rule=nm, small_pos=k["sum"]["small"], medium=k["sum"]["medium"] / k["size"]["medium"], large=k["sum"]["large"] / k["size"]["large"], systems=s["theta"], s_lo=s["lo"], s_hi=s["hi"], s_total=s["total"], people=p["theta"], p_lo=p["lo"], p_hi=p["hi"], p_total=p["total"]))
acc = []; pos = []
for k in range(M):
    ys = system_y(imp["PFOA"][k], imp["PFOS"][k]); q = ys.groupby(cls.reindex(ys.index)).mean(); e = est(ys); acc.append([e[0]["theta"], e[0]["se"], e[1]["theta"], e[1]["se"]]); pos.append([ys[cls.reindex(ys.index) == "small"].sum(), q["medium"], q["large"]])
A = np.array(acc); pos = np.array(pos); n = lab.sum(); r = dict(rule="censored lognormal multiple imputation", small_pos=pos[:, 0].mean(), medium=pos[:, 1].mean(), large=pos[:, 2].mean())
for nm, j, T in [("systems", 0, len(S)), ("people", 2, P.sum())]:
    th = A[:, j].mean(); se = np.sqrt(np.mean(A[:, j + 1] ** 2) + (1 + 1 / M) * A[:, j].var(ddof=1)); lo, hi = [float(z[0]) for z in ac.intervals_vec([th], [se], [n - 9], [n])["kg"]]; k = nm[0]; r.update({nm: th, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_total": th * T, f"{nm}_between_sd": A[:, j].std(ddof=1)})
rows.append(r); R = pd.DataFrame(rows); R.to_csv(OUT / "r08_censoring.csv", index=False); pd.set_option("display.width", 250, "display.max_columns", 40); print(R.round(4).to_string())
