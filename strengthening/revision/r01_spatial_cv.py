"""Random (non-spatial) grouped CV versus multi-block spatial holdouts, with calibration under spatial shift.
Every scheme removes the held fold's larger-system labels from training AND from neighbour references; training-row
neighbour features also exclude the row's own fold. Small-system outcomes never train any model."""
import sys, time
from rev_common import *
from joblib import Parallel, delayed
import lightgbm as lgb
from strengthening.spatial import spatial_transfer as st
K = 10; REPEATS = 3; SEEDS = (0, 1, 2); X = st.BASE + st.NB

def folds(F, scheme, rep):
    rng = np.random.default_rng(100 + rep)
    if scheme == "EPA region": return F.EPA_REGION.astype(int).to_numpy() - 1
    if scheme == "random": return rng.integers(0, K, len(F))
    if scheme == "state": g = F.PRIMACY_AGENCY_CODE.astype(str)
    else:
        s = float(scheme.split("-")[1]); off = rng.random(2) * s
        g = (np.floor((F.lat + off[0]) / s).astype("Int64").astype(str) + "_" + np.floor((F.lon + off[1]) / s).astype("Int64").astype(str))
        g = g.where(F.lat.notna(), "na" + F.PWSID)
    u = pd.unique(g); return g.map(dict(zip(u, rng.permutation(len(u)) % K))).to_numpy()

def task(F, scheme, rep, k):
    F = F.copy(); F["block"] = folds(F, scheme, rep); big = F.size_cat.ne("small")
    tr = F[big & F.block.ne(k)]; te = F[F.block.eq(k)]
    tr = tr.join(st.training_nb(tr)); te = te.join(st.nb_features(te, tr)); tr, te, _ = st.category_maps(tr, te)
    p = np.mean([lgb.LGBMClassifier(**{**st.GB, "n_jobs": 1}, random_state=s).fit(tr[X], tr.y_mcl.astype(int)).predict_proba(te[X])[:, 1] for s in SEEDS], axis=0)
    return pd.DataFrame(dict(PWSID=te.PWSID, scheme=scheme, rep=rep, fold=k, p=p, has50=te.nb_n50.fillna(0).gt(0).to_numpy()))

if __name__ == "__main__":
    t = time.time(); F = st.setup(pd.read_parquet(D / "frame_systems.parquet")); F = F[F.y_mcl.notna()].reset_index(drop=True)
    jobs = [(s, r, k) for s in ["random", "state", "grid-1", "grid-2", "grid-4"] for r in range(REPEATS) for k in range(K)] + [("EPA region", 0, k) for k in range(K)]
    res = pd.concat(Parallel(n_jobs=JOBS)(delayed(task)(F, *j) for j in jobs)); res = res.merge(F[["PWSID", "y_mcl", "size_cat", "EPA_REGION"]], on="PWSID")
    res.to_parquet(OUT / "r01_predictions.parquet", index=False); print(len(res), "done in", round(time.time() - t), "s")
