"""Finite-population design benchmark when the target EPA region supplies no labels: error, calibration and coverage by design.
Medium (large) systems are predicted from large (medium) systems, as in s17; the region-excluded arm rebuilds predictions, error
scores and risk calibration for each target region without that region's source labels or neighbour references."""
import time
from rev_common import *
from joblib import Parallel, delayed
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.isotonic import IsotonicRegression
from model_features import nb_feats, BASE, Q
import s17_census_grid as g17
GB = {**g17.GB, "n_jobs": 1}; N_S = 300; R = 1000
def fit(tr, pop, s, own_region):
    if own_region:
        q = pd.DataFrame(np.nan, index=tr.index, columns=Q)
        for r, rows in tr.groupby("EPA_REGION"): q.loc[rows.index] = nb_feats(rows, tr[tr.EPA_REGION != r]).to_numpy()
    else: q = nb_feats(tr, tr)
    tr = tr.join(q); pop = pop.join(nb_feats(pop, tr)); X = BASE + Q; y = tr.y_mcl.astype(int).to_numpy()
    f = lgb.LGBMClassifier(**GB, random_state=s).fit(tr[X], y).predict_proba(pop[X])[:, 1]; o = np.zeros(len(tr))
    sp = [(np.flatnonzero(tr.EPA_REGION.to_numpy() != r), np.flatnonzero(tr.EPA_REGION.to_numpy() == r)) for r in tr.EPA_REGION.unique()] if own_region else KFold(5, shuffle=True, random_state=s).split(tr)
    for a, b in sp: o[b] = lgb.LGBMClassifier(**GB, random_state=s).fit(tr[X].iloc[a], y[a]).predict_proba(tr[X].iloc[b])[:, 1]
    u = np.clip(lgb.LGBMRegressor(**GB, random_state=s).fit(tr[X], np.abs(y - o)).predict(pop[X]), 1e-3, None)
    return f, u, IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=.999).fit(o, y).predict(f)
def task(pn, tn, s, regime):
    F = pd.read_parquet(D / "frame_features.parquet"); ok = F.y_mcl.notna() & F.lat.notna() & F["pop"].notna(); tr = F[ok & F.size_cat.eq(tn)].reset_index(drop=True); pop = F[ok & F.size_cat.eq(pn)].reset_index(drop=True)
    if regime == "available": f, u, pc = fit(tr, pop, s, False)
    else:
        f, u, pc = np.zeros((3, len(pop)))
        for r in pop.EPA_REGION.unique(): i = np.flatnonzero(pop.EPA_REGION == r); f[i], u[i], pc[i] = fit(tr[tr.EPA_REGION != r].reset_index(drop=True), pop.iloc[i].reset_index(drop=True), s, True)
    y = pop.y_mcl.to_numpy(float); P = pop["pop"].to_numpy(float); d = dict(y=y, P=P, f=f, u=u, pc=pc, sd=np.sqrt(np.clip(f, 1e-3, 1) * (1 - np.clip(f, 1e-3, 1)))); one = np.ones(len(y)); out = []; rng = np.random.default_rng(700 + s); cal = calib(y, f)
    dual = .5 * (.25 * u / u.mean() + .75 * P * u / (P * u).mean()) + .5 * (.25 + .75 * P / P.mean())
    for tgt in ["systems", "people"]:
        a = one if tgt == "systems" else P; truth = np.sum(a * y) / a.sum(); sp = g17.designs_for(d, tgt, N_S); sp["Dual"] = dict(kind="poisson", pi=ac.cap_probs(dual, N_S)); ref = None
        for dn, es in [("SRS", ["hajek", "ppi"]), ("PPS-pop", ["hajek"]), ("Neyman-H5", ["hajek", "ppi"]), ("ANCHOR", ["ppi"]), ("Dual", ["ppi"])]:
            rec = {e: [] for e in es}
            for _ in range(R):
                m, des = g17.draw(sp[dn], rng)
                for e, v in g17.run_estimators(d, a, m, des, sp[dn]["pi"], es).items(): rec[e].append((*v, m.sum()))
            for e in es:
                z = g17.summarise(rec[e], truth); ref = z["rmse"] ** 2 if ref is None else ref
                out.append(dict(population=pn, regime=regime, seed=s, target=tgt, design=dn, estimator=e, auc=auc(y, f), **cal, pred_mean=np.sum(a * f) / a.sum(), truth=truth, efficiency=ref / z["rmse"] ** 2, bias=z["bias"], cov_kg=z["cov_kg"], cov_wald=z["cov_wald"], wid_kg=z["wid_kg"]))
    return out
if __name__ == "__main__":
    t = time.time(); r = Parallel(n_jobs=JOBS)(delayed(task)(p, q, s, g) for p, q in [("medium", "large"), ("large", "medium")] for g in ["available", "region excluded"] for s in range(5))
    T = pd.DataFrame([x for y in r for x in y]); T.to_csv(OUT / "r06_by_seed.csv", index=False); k = ["population", "target", "design", "estimator", "regime"]
    G = T.groupby(k).agg(auc=("auc", "mean"), citl=("citl", "mean"), slope=("slope", "mean"), eff=("efficiency", "mean"), cov=("cov_kg", "mean"), cov_min=("cov_kg", "min"), width=("wid_kg", "mean")).reset_index(); G.to_csv(OUT / "r06_region_excluded_designs.csv", index=False); pd.set_option("display.width", 220, "display.max_rows", 99); print(G.round(3).to_string(), round(time.time() - t), "s")
