"""Hyperparameter tuning and alternative tree ensembles for the larger-system predictor; national estimate under each model."""
import time, sys
from rev_common import *
from joblib import Parallel, delayed
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from strengthening.spatial import spatial_transfer as st
X = st.BASE + st.NB; SEEDS = (0, 1, 2); BASE_GB = {**st.GB, "n_jobs": 1}
def design(F, region):
    big = F.size_cat.ne("small") & F.y_mcl.notna(); tr = F[big]; te = F[F.size_cat.eq("small")]
    if region is not None: tr = tr[tr.block.ne(region)]; te = te[te.block.eq(region)]; tr = tr.join(st.training_nb(tr))
    else: tr = tr.join(st.nb_features(tr, tr))
    te = te.join(st.nb_features(te, tr)); tr, te, _ = st.category_maps(tr, te); return tr, te
def num(d):
    x = d[X].copy()
    for c in ["owner", "state", "region"]: x[c] = x[c].cat.codes.replace(-1, np.nan)
    return x.astype(float)
def fit(name, tr, te, s, par=None):
    y = tr.y_mcl.astype(int); A, B = num(tr), num(te)
    if name.startswith("LightGBM"): return lgb.LGBMClassifier(**{**BASE_GB, **(par or {})}, random_state=s).fit(tr[X], y).predict_proba(te[X])[:, 1]
    if name == "XGBoost": return xgb.XGBClassifier(n_estimators=500, learning_rate=.02, max_depth=4, min_child_weight=10, subsample=.8, colsample_bytree=.7, n_jobs=1, random_state=s).fit(A, y).predict_proba(B)[:, 1]
    if name == "CatBoost": return CatBoostClassifier(iterations=500, learning_rate=.03, depth=5, thread_count=1, verbose=0, random_seed=s).fit(A, y).predict_proba(B)[:, 1]
    med = A.median(); A, B = [pd.concat([z.fillna(med), z[["lat", "nb_mcl50", "nb_dmin"]].isna().astype(int).add_suffix("_na")], axis=1) for z in (A, B)]
    M = RandomForestClassifier if name == "Random forest" else ExtraTreesClassifier
    return M(n_estimators=500, min_samples_leaf=5, max_features="sqrt", n_jobs=1, random_state=s).fit(A, y).predict_proba(B)[:, 1]
def tune_one(tr, folds, par):
    ll = []; au = []
    for k in range(5):
        a, b = tr[folds != k], tr[folds == k]; p = np.clip(lgb.LGBMClassifier(**{**BASE_GB, **par}, random_state=0).fit(a[X], a.y_mcl.astype(int)).predict_proba(b[X])[:, 1], 1e-4, 1 - 1e-4); yb = b.y_mcl.to_numpy(float)
        ll.append(-np.mean(yb * np.log(p) + (1 - yb) * np.log(1 - p))); au.append(auc(yb, p))
    return dict(par, logloss=np.mean(ll), auc=np.mean(au))
if __name__ == "__main__":
    t = time.time(); F = st.setup(pd.read_parquet(D / "frame_systems.parquet")); dat = dict(zip([None] + list(range(1, 11)), Parallel(n_jobs=JOBS)(delayed(design)(F, r) for r in [None] + list(range(1, 11))))); print("data", round(time.time() - t), flush=True)
    rng = np.random.default_rng(42); tr = dat[None][0]; st_u = pd.unique(tr.PRIMACY_AGENCY_CODE); fo = tr.PRIMACY_AGENCY_CODE.map(dict(zip(st_u, rng.permutation(len(st_u)) % 5))).to_numpy()
    grid = [dict(n_estimators=500, learning_rate=.02, num_leaves=15, min_child_samples=30, subsample=.8, colsample_bytree=.7, reg_lambda=0.)] + [dict(n_estimators=int(rng.choice([200, 400, 600, 900])), learning_rate=float(rng.choice([.01, .02, .04])), num_leaves=int(rng.choice([4, 7, 15, 31])), min_child_samples=int(rng.choice([10, 30, 60, 120])), subsample=float(rng.choice([.6, .8, 1.])), colsample_bytree=float(rng.choice([.4, .7, 1.])), reg_lambda=float(rng.choice([0., 1., 10.]))) for _ in range(40)]
    T = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(tune_one)(tr, fo, g) for g in grid)); T["fixed_setting"] = [True] + [False] * 40; T.to_csv(OUT / "r02_tuning.csv", index=False); T = T.sort_values("logloss"); print(T.head(5).to_string(), "\nfixed rank", T.fixed_setting.to_numpy().argmax() + 1, T[T.fixed_setting].to_string(), round(time.time() - t), flush=True)
    b = T.iloc[0]; best = {k: (int(b[k]) if k in ("n_estimators", "num_leaves", "min_child_samples") else float(b[k])) for k in grid[0]}
    names = ["LightGBM (fixed)", "LightGBM (tuned)", "XGBoost", "CatBoost", "Random forest", "Extra trees"]
    jobs = [(n, r, s) for n in names for r in dat for s in SEEDS]; res = Parallel(n_jobs=JOBS)(delayed(fit)(n, *dat[r], s, best if "tuned" in n else None) for n, r, s in jobs)
    P = pd.concat([pd.DataFrame(dict(PWSID=dat[r][1].PWSID.to_numpy(), model=n, region=-1 if r is None else r, seed=s, p=p)) for (n, r, s), p in zip(jobs, res)])
    S = pd.read_parquet(D / "small_frame_anchor.parquet", columns=["PWSID", "cell", "P", "y_mcl"]).set_index("PWSID"); lab = S.y_mcl.notna().to_numpy(); y = S.y_mcl.fillna(0).to_numpy(float); rows = []
    for n in names:
        q = P[P.model.eq(n)]; av = q[q.region.eq(-1)].groupby("PWSID").p.mean().reindex(S.index).to_numpy(); co = q[q.region.ne(-1)].groupby("PWSID").p.mean().reindex(S.index).to_numpy()
        for reg, p in [("available", av), ("region excluded", co)]:
            r = dict(model=n, regime=reg, auc=auc(y[lab], p[lab]), brier=np.mean((y[lab] - p[lab]) ** 2), **calib(y[lab], p[lab]), pred_mean=p.mean())
            for tg, a in [("systems", np.ones(len(S))), ("people", S.P.to_numpy(float))]: e = burden(y, p, a, S.cell, lab); r.update({f"{tg}": e["theta"], f"{tg}_lo": e["lo"], f"{tg}_hi": e["hi"], f"{tg}_total": e["total"]})
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(OUT / "r02_learners.csv", index=False); pd.set_option("display.width", 250, "display.max_columns", 40); print(R.round(4).to_string(), "\n", best, round(time.time() - t), "s")
