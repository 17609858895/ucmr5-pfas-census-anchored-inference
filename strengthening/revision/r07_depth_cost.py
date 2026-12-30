"""Michigan and Washington cohorts: completion fraction q, fixed per-system cost, objective weight rho and prediction information."""
import time
from rev_common import *
from joblib import Parallel, delayed
from strengthening.method.estimator_core import estimate, hajek
from strengthening.method.external_neyman_two_phase import neyman_plans
R = 1000; B0 = 300; C = pd.read_csv(ROOT / "ext/external_cohort_v2_frozen.csv", dtype={"PWSID": str}); cold = pd.read_parquet(ROOT / "spatial/spatial_predictions_frame.parquet", columns=["PWSID", "neighbours"]).rename(columns={"neighbours": "cold_f"}); C = C.merge(cold, on="PWSID", how="left"); assert C.cold_f.notna().all()
def probs(s, c, B):
    lo, hi = 0., 1e9 / max(s.mean(), 1e-12)
    for _ in range(200):
        t = np.sqrt(max(lo, 1e-15) * hi); lo, hi = (t, hi) if np.sum(np.minimum(1, t * s) * c) < B else (lo, t)
    return np.minimum(1, hi * s)
def dual(u, P, rho): return .5 * (rho * u / u.mean() + (1 - rho) * P * u / (P * u).mean()) + .5 * (rho + (1 - rho) * P / P.mean())
def run(state, alloc, q0, fixed, info, rho, seed):
    g = C[C.external_state.eq(state)]; y, yt, P, cF, cR = [g[k].to_numpy(float) for k in ["y_full", "y_R12", "P", "c_full", "c_R12"]]; f = (g.f if info == "available" else g.cold_f).to_numpy(float); sd = np.sqrt(np.clip(f, 1e-5, 1) * (1 - np.clip(f, 1e-5, 1))); u = g.u.to_numpy(float) if info == "available" else sd
    N = len(y); one = np.ones(N); q = np.full(N, q0); unit = q0 * cF + (1 - q0) * cR + fixed; B = B0 * (cF.mean() + fixed); out = []; yr = y if q0 == 1 else yt
    pi0 = probs(dual(u, P, rho) if alloc == "dual" else one if alloc == "equal" else P, unit, B) if alloc != "neyman" else None
    for tgt, a in [("systems", one), ("people", P)]:
        rng = np.random.default_rng(seed); truth = np.sum(a * y) / a.sum(); rows = []
        if alloc == "neyman": st, Nh, low, high, pr = neyman_plans(f, a, unit, B)
        for _ in range(R):
            if alloc == "neyman": nh = high[2] if rng.random() < pr else low[2]; I = ac.draw_stratified(st, nh, rng); pi = (nh / Nh)[st]
            else: pi = pi0; I = rng.random(N) < pi
            J = rng.random(N) < q; rows.append(hajek(y, yr, f, a, pi, I, J, q) if alloc in ("equal", "pps") else estimate(y, yr, f, a, pi, I, J, np.maximum(q, 1e-9), "tuned"))
        x = np.array([r[:4] for r in rows]); lo, hi = ac.intervals_vec(*x.T)["kg"]; e = x[:, 0] - truth
        out.append(dict(state=state, alloc=alloc, q=q0, fixed=fixed, info=info, rho=rho if alloc == "dual" else np.nan, target=tgt, mse=np.mean(e ** 2), bias=e.mean(), cov=np.mean((lo <= truth) & (truth <= hi)), width=np.mean(hi - lo), n=x[:, 3].mean(), missed0=np.mean([r[6] == 0 for r in rows])))
    return out
if __name__ == "__main__":
    t = time.time(); J = []
    for si, s in enumerate(["MI", "WA"]):
        J += [(s, al, q, 0., "available", .25, 11 + si) for al in ["neyman", "dual", "equal", "pps"] for q in [0., .1, .2, .3, .4, .5, 1.]]
        J += [(s, al, q, fx, "available", .25, 11 + si) for al in ["neyman", "dual"] for q in [.2, 1.] for fx in [.5, 1., 2., 4., 8.]]
        J += [(s, "dual", .2, 0., "available", r, 11 + si) for r in [0., .5, .75, 1.]] + [(s, al, q, 0., "region excluded", .25, 11 + si) for al in ["neyman", "dual"] for q in [.2, 1.]]
    T = pd.DataFrame([x for r in Parallel(n_jobs=JOBS)(delayed(run)(*j) for j in J) for x in r]); ref = T[(T.alloc.eq("equal")) & T.q.eq(1) & T.fixed.eq(0)].set_index(["state", "target"]).mse; T["mse_vs_srs"] = [r.mse / ref[(r.state, r.target)] for r in T.itertuples()]
    ff = T[T.q.eq(1) & T["info"].eq("available") & T.rho.isin([.25]) | (T.q.eq(1) & T["info"].eq("available") & T.alloc.ne("dual"))].set_index(["state", "alloc", "fixed", "target"]).mse; T["mse_vs_full_depth"] = [r.mse / ff.get((r.state, r.alloc, r.fixed, r.target), np.nan) for r in T.itertuples()]
    T.to_csv(OUT / "r07_depth_cost.csv", index=False); pd.set_option("display.width", 220, "display.max_rows", 300); show = T.pivot_table(index=["alloc", "info", "rho", "fixed", "q"], columns=["state", "target"], values=["mse_vs_srs", "mse_vs_full_depth", "cov"], dropna=False).dropna(how="all"); print(show.round(3).to_string()); print(round(time.time() - t), "s")
