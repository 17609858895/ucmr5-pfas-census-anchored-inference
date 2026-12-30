"""TreeSHAP attribution and partial dependence for the national predictor (LightGBM, seeds 0-4) on the small-system inventory."""
from rev_common import *
import shap, lightgbm as lgb
from joblib import Parallel, delayed
from s19_small_frame_burden import GB
A = pd.read_parquet(D / "frame_features.parquet"); F = pd.read_parquet(D / "frame_systems.parquet"); nb = [c for c in A if c.startswith("nb_")]
F = F.merge(A[["PWSID"] + nb], on="PWSID", how="left"); import s19_small_frame_burden as s19; F, X = s19.build_table(); big = F[F.size_cat.isin(["medium", "large"]) & F.y_mcl.notna()]; sm = F[F.size_cat.eq("small")].reset_index(drop=True)
M = Parallel(n_jobs=5)(delayed(lambda s: lgb.LGBMClassifier(**{**GB, "n_jobs": 4}, random_state=s).fit(big[X], big.y_mcl.astype(int)))(s) for s in range(5))
z = pd.read_parquet(D / "small_frame_anchor.parquet", columns=["PWSID", "f"]).set_index("PWSID").f; chk = np.mean([m.predict_proba(sm[X])[:, 1] for m in M], 0); print("max |refit - frozen f| =", np.abs(chk - z.reindex(sm.PWSID).to_numpy()).max())
E1 = sm[sm.y_mcl.notna()]; E2 = sm.sample(4000, random_state=0)
def sv(m, d): v = shap.TreeExplainer(m).shap_values(d[X]); return v[1] if isinstance(v, list) else v
S1 = np.mean(Parallel(n_jobs=5)(delayed(sv)(m, E1) for m in M), 0); S2 = np.mean(Parallel(n_jobs=5)(delayed(sv)(m, E2) for m in M), 0)
imp = pd.DataFrame(dict(feature=X, monitored=np.abs(S1).mean(0), inventory=np.abs(S2).mean(0))); imp["monitored_pct"] = 100 * imp.monitored / imp.monitored.sum(); imp["inventory_pct"] = 100 * imp.inventory / imp.inventory.sum(); imp = imp.sort_values("monitored", ascending=False); imp.to_csv(OUT / "r03_shap_importance.csv", index=False); print(imp.head(20).round(3).to_string())
grp = {**{c: "Neighbouring outcomes" for c in nb}, **{c: "Location and administration" for c in ["lat", "lon", "state", "region"]}, **{c: "Source and infrastructure" for c in ["sw", "purch", "n_wells", "n_intakes", "n_springs", "n_consec", "n_sources", "n_treat_plants", "n_sellers"]}, **{c: "Size, type and ownership" for c in ["lpop", "lconn", "cws", "owner", "school", "whole", "age"]}}; print(imp.groupby(imp.feature.map(grp))[["monitored_pct", "inventory_pct"]].sum())
np.savez_compressed(OUT / "r03_shap.npz", S=S1, X=E1[X].astype(float).to_numpy(), names=np.array(X)); rows = []
for v in imp.feature.head(6):
    d = E2.copy(); g = np.unique(np.nanquantile(sm[v].astype(float), np.linspace(.02, .98, 25)))
    for x in g:
        d[v] = x; p = np.array([m.predict_proba(d[X])[:, 1].mean() for m in M]); rows.append(dict(feature=v, x=x, p=p.mean(), lo=p.min(), hi=p.max()))
pd.DataFrame(rows).to_csv(OUT / "r03_pdp.csv", index=False)
