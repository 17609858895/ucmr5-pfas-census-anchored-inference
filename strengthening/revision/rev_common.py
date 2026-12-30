"""Shared helpers for the revision analyses (paths, estimator wrappers, calibration, bootstrap)."""
from pathlib import Path
import os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
# ANCHOR_WORKDIR holds data_derived/, ext/ and spatial/ (see README.md in this folder); results go to results/revision.
ROOT = Path(os.environ.get("ANCHOR_WORKDIR", Path.cwd())).resolve(); REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (Path(__file__).resolve().parent, REPO / "legacy_support" / "analysis", REPO / "analysis", REPO) if p.exists()]
D = ROOT / "data_derived"; OUT = ROOT / "results" / "revision"; OUT.mkdir(parents=True, exist_ok=True)
JOBS = int(os.environ.get("ANCHOR_JOBS", min(8, os.cpu_count() or 1)))  # worker processes; results do not depend on this number
import anchor_core as ac  # noqa: E402

def cell_design(cell, lab):
    """Working post-stratification design: strata = cells, SRS within cells."""
    c = pd.Series(cell).astype("category").cat.codes.to_numpy(); H = c.max() + 1
    Nh = np.bincount(c, minlength=H).astype(float); nh = np.bincount(c[lab], minlength=H)
    return c, Nh, nh

def burden(y, f, a, cell, lab, mode="tuned"):
    """Model-assisted (mode tuned / float lambda) or direct Hajek (mode None) estimate with KG interval."""
    c, Nh, nh = cell_design(cell, lab); keep = nh >= 2; inc = keep[c]; m = lab & inc
    pi = (nh / Nh)[c[m]]; w = 1 / pi; A = a[inc].sum(); des = ("strat", c[m], Nh, nh)
    if mode is None:
        th, se, df = ac.est_hajek(y[m], a[m], w, pi, A, des); lam = 0.0
    else:
        lam = ac._lam(y[m], f[m], a[m], w) if mode == "tuned" else (optimal_lambda(y[m], f[m], a[m], c[m], Nh, nh) if mode == "optimal" else float(mode))
        th, se, df = ac.est_ppi(y[m], f[m], a[m], w, pi, A, np.sum(a[inc] * f[inc]), des, lam=lam)
    iv = ac.intervals_vec([th], [se], [df], [m.sum()])["kg"]
    return dict(theta=th, se=se, lo=float(iv[0][0]), hi=float(iv[1][0]), lam=float(lam), n=int(m.sum()), total=th * A, total_lo=float(iv[0][0]) * A, total_hi=float(iv[1][0]) * A)

def optimal_lambda(y, f, a, h, Nh, nh):
    """Design-optimal coefficient: argmin over lambda of the stratified design variance of the difference estimator,
    lambda* = sum_h k_h S_h(ay, af) / sum_h k_h S_h^2(af), k_h = N_h^2 (1/n_h - 1/N_h); design-consistent plug-in."""
    num = den = 0.0
    for s in np.unique(h):
        i = h == s
        if i.sum() < 2: continue
        k = Nh[s] ** 2 * (1 / nh[s] - 1 / Nh[s]); C = np.cov(a[i] * y[i], a[i] * f[i], ddof=1)
        num += k * C[0, 1]; den += k * C[1, 1]
    return num / den

def calib(y, p, w=None):
    """Logistic recalibration: intercept with slope fixed at 1 (calibration-in-the-large), and joint intercept and slope."""
    y = np.asarray(y, float); x = logit(np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)); w = np.ones(len(y)) if w is None else w / np.mean(w)
    def nll(b, fix): eta = b[0] + (x if fix else b[1] * x); return np.sum(w * (np.logaddexp(0, eta) - y * eta))
    a0 = minimize(nll, [0.0], args=(True,), method="BFGS").x[0]; j = minimize(nll, [a0, 1.0], args=(False,), method="BFGS").x
    return dict(citl=a0, intercept=j[0], slope=j[1])

def auc(y, p):
    y = np.asarray(y); return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
