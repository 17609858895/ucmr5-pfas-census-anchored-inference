"""Same pipeline for other PFAS endpoints: the other April 2024 NPDWR endpoints and detection of short-chain/unregulated PFAS."""
import time
from rev_common import *
from joblib import Parallel, delayed
import lightgbm as lgb
from common import complete_schedule, endpoints
from strengthening.spatial import spatial_transfer as st
SEEDS = (0, 1, 2)
def tables():
    le = complete_schedule(); e = endpoints(le); g = e.groupby("PWSID")
    o = pd.DataFrame({"PFOA/PFOS MCL": g.E_PFOAS.max(), "PFOA MCL": g.avg_PFOA.max().ge(4.05).astype(int), "PFOS MCL": g.avg_PFOS.max().ge(4.05).astype(int),
        "PFHxS MCL": g.avg_PFHxS.max().ge(15).astype(int), "PFNA MCL": g.avg_PFNA.max().ge(15).astype(int), "HFPO-DA MCL": g["avg_HFPO-DA"].max().ge(15).astype(int),
        "Hazard Index": g.E_HI.max(), "Any April 2024 MCL": g.E_2024.max()})
    v = [c for c in le.columns if c.startswith("v_") and c != "v_lithium"]; d = le.groupby("PWSID")[v].max().notna().astype(int)
    for c in ["PFBA", "PFPeA", "PFHxA", "PFHpA", "PFBS", "PFHxS", "6:2 FTS"]: o[c + " detected"] = d["v_" + c]
    o["Any PFAS detected"] = d.max(axis=1); return o.reset_index()
def fit_predict(F, name, region):
    F = F.copy(); F["y_mcl"] = F[name]; F["y_det"] = F["Any PFAS detected"]
    src = F[F.size_cat.ne("small") & F.y_mcl.notna()]; te = F[F.size_cat.eq("small")]
    if region is not None: src = src[src.block.ne(region)]; te = te[te.block.eq(region)]; src = src.join(st.training_nb(src))
    else: src = src.join(st.nb_features(src, src))
    te = te.join(st.nb_features(te, src)); X = st.BASE + st.NB; tr, te, _ = st.category_maps(src, te)
    p = np.mean([lgb.LGBMClassifier(**{**st.GB, "n_jobs": 1}, random_state=s).fit(tr[X], tr.y_mcl.astype(int)).predict_proba(te[X])[:, 1] for s in SEEDS], axis=0)
    return name, region, pd.Series(p, index=te.PWSID)
if __name__ == "__main__":
    t = time.time(); o = tables(); F = st.setup(pd.read_parquet(D / "frame_systems.parquet")).merge(o, on="PWSID", how="left")
    names = [c for c in o.columns if c != "PWSID"]; big = F.size_cat.ne("small"); lab = F.size_cat.eq("small") & F["PFOA/PFOS MCL"].notna()
    assert (F.loc[F.y_mcl.notna(), "PFOA/PFOS MCL"] == F.loc[F.y_mcl.notna(), "y_mcl"]).all()
    count = pd.DataFrame({"larger_n": F.loc[big, names].notna().sum(), "larger_pos": F.loc[big, names].sum(), "small_n": F.loc[lab, names].notna().sum(), "small_pos": F.loc[lab, names].sum()}); print(count)
    todo = [n for n in names if count.larger_pos[n] >= 50 and count.small_pos[n] >= 3]
    res = Parallel(n_jobs=JOBS)(delayed(fit_predict)(F, n, r) for n in todo for r in [None] + list(range(1, 11)))
    sm = pd.read_parquet(D / "small_frame_anchor.parquet")[["PWSID", "cell", "P", "EPA_REGION"]].merge(o, on="PWSID", how="left").set_index("PWSID"); rows = []; keep = {}
    for n in names:
        y = sm[n].to_numpy(float); l = sm[n].notna().to_numpy(); r = dict(endpoint=n, **count.loc[n].to_dict()); one = np.ones(len(sm))
        h = burden(np.nan_to_num(y), one * 0, one, sm.cell, l, None); r.update(direct=h["theta"], direct_lo=h["lo"], direct_hi=h["hi"])
        if n in todo:
            av = [p for a, b, p in res if a == n and b is None][0].reindex(sm.index); co = pd.concat([p for a, b, p in res if a == n and b is not None]).reindex(sm.index)
            r.update(auc_available=auc(y[l], av[l]), auc_region_excluded=auc(y[l], co[l]), pred_mean=av.mean()); keep[n] = av
            for tgt, a in [("systems", one), ("people", sm.P.to_numpy(float))]:
                b = burden(np.nan_to_num(y), av.to_numpy(), a, sm.cell, l); r.update({f"{tgt}_{k}": b[k] for k in ["theta", "lo", "hi", "total", "total_lo", "total_hi"]})
            cc = calib(y[l], av[l]); r.update(cal_slope=cc["slope"], citl=cc["citl"])
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "r05_other_pfas.csv", index=False); o.to_parquet(OUT / "endpoints.parquet"); pd.set_option("display.width", 250, "display.max_columns", 40); print(pd.DataFrame(rows).round(4).to_string()); print(round(time.time() - t), "s")
