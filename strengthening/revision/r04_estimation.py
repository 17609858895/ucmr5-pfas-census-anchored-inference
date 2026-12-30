"""Estimator, selection, missing-geography, balance, sample-flow and official-estimate sensitivities (frozen national predictions)."""
from rev_common import *
from scipy.stats import norm
S = pd.read_parquet(D / "small_frame_anchor.parquet"); lab = S.y_mcl.notna().to_numpy(); y = S.y_mcl.fillna(0).to_numpy(float); f = S.f.to_numpy(); N = len(S); one = np.ones(N); P = S.P.to_numpy(float)
T = [("systems", one), ("people", P)]; pd.set_option("display.width", 250, "display.max_columns", 40); rows = []
# (a) coefficient of the difference estimator
for t, a in T:
    for nm, m in [("direct (lambda=0, Hajek)", None), ("exact difference, lambda=1", 1.0), ("primary tuned", "tuned"), ("design-optimal", "optimal")]: rows.append(dict(target=t, estimator=nm, **burden(y, f, a, S.cell, lab, m)))
A = pd.DataFrame(rows); A.to_csv(OUT / "r04a_lambda.csv", index=False); print(A.round(5).to_string())
# (b) selection-mechanism sensitivity: unmonitored/monitored odds ratio Gamma inside cells
c, Nh, nh = cell_design(S.cell, lab); ph = np.bincount(c[lab], y[lab], minlength=len(Nh)) / nh
def shift(theta_obs_cells, g): q = theta_obs_cells; q2 = g * q / (1 - q + g * q); return q2
rng = np.random.default_rng(20261226); R = 20000; rows = []; idx = [np.flatnonzero(lab & (c == h)) for h in range(len(Nh))]
for t, a in T:
    Ah = np.bincount(c, a, minlength=len(Nh)); Ao = np.bincount(c[lab], a[lab], minlength=len(Nh)); yo = np.array([np.sum(a[i] * y[i]) for i in idx])
    pw = np.array([np.sum(a[i] * y[i]) / np.sum(a[i]) for i in idx]); base = burden(y, f, a, S.cell, lab)
    def total(p, g): return (yo + (Ah - Ao) * shift(p, g)).sum() / a.sum()
    # Within-cell bootstrap of the cell proportions
    bp = np.stack([[(lambda k: np.sum(a[k] * y[k]) / np.sum(a[k]))(rng.choice(i, len(i))) for i in idx] for _ in range(4000)])
    for G in [1.25, 1.5, 2.0, 3.0]:
        lo = np.quantile([total(b, 1 / G) for b in bp], .025); hi = np.quantile([total(b, G) for b in bp], .975)
        # KG interval endpoints shifted by the scenario (union over Gamma in [1/G, G])
        s_lo = total(pw, 1 / G) / total(pw, 1); s_hi = total(pw, G) / total(pw, 1)
        rows.append(dict(target=t, kind="union over Gamma", G=G, point_lo=total(pw, 1 / G), point_hi=total(pw, G), lo=base["lo"] * s_lo, hi=base["hi"] * s_hi, boot_lo=lo, boot_hi=hi))
    # probabilistic propagation: log Gamma_h ~ N(0, sigma) with 95% of mass within [1/G, G]; common or independent across cells
    for G in [1.5, 2.0, 3.0]:
        for dep in ["common", "independent"]:
            sg = np.log(G) / norm.ppf(.975); k = rng.integers(0, len(bp), R); z = rng.normal(0, sg, (R, 1 if dep == "common" else len(Nh))); th = np.array([total(bp[i], np.exp(u)) for i, u in zip(k, z)])
            rows.append(dict(target=t, kind=f"probabilistic, {dep}", G=G, point_lo=np.nan, point_hi=np.median(th), lo=np.quantile(th, .025), hi=np.quantile(th, .975)))
B = pd.DataFrame(rows); B["count_lo"] = [r.lo * (N if r.target == "systems" else P.sum()) for r in B.itertuples()]; B["count_hi"] = [r.hi * (N if r.target == "systems" else P.sum()) for r in B.itertuples()]; B.to_csv(OUT / "r04b_selection.csv", index=False); print(B.round(4).to_string())
# (c) systems without coordinates
nog = S.lat.isna().to_numpy(); print("no coords", nog.sum(), "observed", (nog & lab).sum(), "observed positives", y[nog & lab].sum(), "population", P[nog].sum()); print(pd.crosstab(S.cell, nog)); rows = []
print("share NTNCWS no-coord/coord", (S.PWS_TYPE_CODE[nog] == "NTNCWS").mean(), (S.PWS_TYPE_CODE[~nog] == "NTNCWS").mean(), "mean f", f[nog].mean(), f[~nog].mean()); print(S[nog].PRIMACY_AGENCY_CODE.value_counts().head(8))
for t, a in T:
    b0 = burden(y, f, a, S.cell, lab); k = ~nog; b1 = burden(y[k], f[k], a[k], S.cell[k], lab[k]); ph_a = np.array([np.sum(a[i] * y[i]) / np.sum(a[i]) for i in idx]); exp_no = np.sum(a[nog & ~lab] * ph_a[c[nog & ~lab]]); obs = np.sum(a[nog & lab] * y[nog & lab])
    up = np.array([burden(y, f, one, S.cell, lab)["hi"]])  # noqa
    cellhi = np.array([ac.intervals_vec([p], [np.sqrt(p * (1 - p) / n) if 0 < p < 1 else 0], [n - 1], [n])["kg"][1][0] for p, n in zip(ph, nh)]); hi_no = np.sum(a[nog & ~lab] * cellhi[c[nog & ~lab]])
    rows += [dict(target=t, case="all systems (primary)", share=b0["theta"], total=b0["total"], lo=b0["total_lo"], hi=b0["total_hi"]), dict(target=t, case="exclude no-coordinate systems from frame and sample", share=b1["theta"], total=b1["total"], lo=b1["total_lo"], hi=b1["total_hi"])]
    for nm, v in [("none exceeds", obs), ("cell-mean rate", obs + exp_no), ("cell upper 95% limits", obs + hi_no), ("all exceed (worst case)", np.sum(a[nog]) - np.sum(a[nog & lab]) + obs)]: rows.append(dict(target=t, case="coordinate-known estimate + " + nm, total=b1["total"] + v, share=(b1["total"] + v) / a.sum()))
C = pd.DataFrame(rows); C.to_csv(OUT / "r04c_missing_geography.csv", index=False); print(C.round(4).to_string())
# (d) balance of monitored and unmonitored systems within cells
V = pd.DataFrame(dict(log10_population=S.lpop, log10_connections=S.lconn, system_age=S.age, wells=np.log1p(S.n_wells), sources=np.log1p(S.n_sources), treatment_plants=np.log1p(S.n_treat_plants), community=S.cws, purchased=S.purch, private_owner=S.OWNER_TYPE_CODE.eq("P").astype(int), local_owner=S.OWNER_TYPE_CODE.eq("L").astype(int), latitude=S.lat, longitude=S.lon, predicted_risk=S.f, no_coordinates=S.lat.isna().astype(int)))
for r in range(1, 11): V[f"EPA region {r}"] = pd.to_numeric(S.EPA_REGION).eq(r).astype(int)
w = np.where(lab, (Nh - nh)[c] / nh[c], 1.0); rows = []
for v in V:
    x = V[v].to_numpy(float); ok = ~np.isnan(x); m1 = np.average(x[lab & ok], weights=w[lab & ok]); m0 = x[~lab & ok].mean(); raw1 = x[lab & ok].mean(); s = x[~lab & ok].std(); rows.append(dict(variable=v, monitored_raw=raw1, monitored_weighted=m1, unmonitored=m0, smd_raw=(raw1 - m0) / s, smd_weighted=(m1 - m0) / s))
Dd = pd.DataFrame(rows); Dd.to_csv(OUT / "r04d_balance.csv", index=False); print(Dd.round(3).to_string())
# (e) monitoring rate by fine population band, split of the 1,001-3,300 band, reclassification
fine = pd.cut(S["pop"], [-1, 100, 500, 1000, 1500, 2000, 2500, 3000, 3299, 3300]); print(pd.DataFrame(dict(N=S.groupby(fine, observed=False).size(), n=S[lab].groupby(fine[lab], observed=False).size(), pos=S[lab].groupby(fine[lab], observed=False).y_mcl.sum())).assign(rate=lambda d: 100 * d.n / d.N))
for cut in [2000, 2500, 3000]:
    cell2 = S.cell.where(~((S["pop"] > cut)), S.cell + "|hi"); print("split at", cut, {t: {k: round(v, 5) for k, v in burden(y, f, a, cell2, lab).items() if k in ("theta", "lo", "hi", "total")} for t, a in T})
