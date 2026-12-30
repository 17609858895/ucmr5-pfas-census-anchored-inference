"""Figs. S6 and S7 (added in revision), drawn from the tables written by the revision scripts.

Fig. S6: discrimination and calibration under random, spatial-block, state and EPA-region folds (r01_spatial_cv.csv).
Fig. S7: TreeSHAP importance and partial dependence of the national predictor (r03_shap_importance.csv, r03_pdp.csv).
"""
from strengthening import paths
import strengthening.external.render_external_figures as base
from strengthening.external.render_external_figures import np, pd, Line2D, Patch, layout, PAL, INK, style, fs
R = paths.WORKDIR / 'results/revision'
CV = pd.read_csv(R / 'r01_spatial_cv.csv'); IMP = pd.read_csv(R / 'r03_shap_importance.csv'); PDP = pd.read_csv(R / 'r03_pdp.csv')
SCH = [('random', 'Random'), ('grid-1', '1° blocks'), ('grid-2', '2° blocks'), ('grid-4', '4° blocks'), ('state', 'States'), ('EPA region', 'EPA regions')]
POP = [('small', PAL[0], 'o', -.14, 'Small systems (n = 970)'), ('larger', PAL[1], 'D', .14, 'Larger systems (n = 9,229)')]
MUTED = fs.MUTED if hasattr(fs, 'MUTED') else '#7F8793'


def cv_panel(col, label, ref, xlim, ticks, first=False):
    def draw(fig, ss, ctx):
        show = first or ctx['standalone']
        if ctx['standalone']:
            g = ss.subgridspec(2, 1, height_ratios=[.16, 1], hspace=.04); la = fig.add_subplot(g[0]); la.axis('off'); key(la, 1); ss = g[1]
        ax = fig.add_subplot(ss)
        for t, c, mk, dy, _ in POP:
            d = CV[CV.target.eq(t)].set_index('scheme').loc[[k for k, _ in SCH]]; y = np.arange(len(SCH)) + dy
            if col == 'auc': ax.errorbar(d.auc, y, xerr=[d.auc - d.lo, d.hi - d.auc], fmt='none', ecolor=c, elinewidth=1.2, capsize=2, zorder=2)
            else: ax.plot(d[col], y, color=c, lw=.9, alpha=.6, zorder=1)
            ax.plot(d[col], y, ls='', marker=mk, ms=6, mfc=c, mec=INK, mew=.6, zorder=3)
        ax.axvline(ref, color=MUTED, lw=.9, ls='--', zorder=0)
        ax.set_yticks(range(len(SCH)), [l for _, l in SCH] if show else [''] * len(SCH)); ax.set_ylim(len(SCH) - .5, -.5)
        ax.set_xlim(*xlim); ax.set_xticks(ticks); style(ax, xlabel=label)
    return draw


def key(ax, ncol=2):
    ax.legend(handles=[Line2D([], [], ls='', marker=mk, ms=6, mfc=c, mec=INK, mew=.6, label=l) for _, c, mk, _, l in POP], loc='center', ncol=ncol, handletextpad=.3, columnspacing=2, borderpad=0, frameon=False)


def layout_s6(fig):
    g = fig.add_gridspec(2, 1, height_ratios=[.09, 1], left=.07, right=.99, top=.985, bottom=.05, hspace=.03); la = fig.add_subplot(g[0]); la.axis('off'); key(la)
    s = g[1].subgridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=.12); return [s[0], s[1], s[2]]


NAMES = {'nb_kmcl': 'Neighbour exceedance (kernel)', 'lpop': 'Service population', 'nb_mcl50': 'Neighbour exceedance (50 km)', 'n_wells': 'Wells', 'n_treat_plants': 'Treatment plants', 'lon': 'Longitude',
         'nb_det50': 'Neighbour detection (50 km)', 'lconn': 'Service connections', 'nb_mcl25': 'Neighbour exceedance (25 km)', 'n_sources': 'Water sources', 'nb_det10': 'Neighbour detection (10 km)', 'nb_n50': 'Neighbour count (50 km)'}
GRP = {'Neighbouring outcomes': PAL[1], 'Size, type and ownership': PAL[2], 'Source and infrastructure': PAL[3], 'Location and administration': PAL[4]}
group = lambda f: 'Neighbouring outcomes' if f.startswith('nb_') else 'Location and administration' if f in ('lat', 'lon', 'state', 'region') else 'Size, type and ownership' if f in ('lpop', 'lconn', 'cws', 'owner', 'school', 'whole', 'age') else 'Source and infrastructure'


def importance(fig, ss, ctx):
    d = IMP.head(12); total = IMP.assign(g=IMP.feature.map(group)).groupby('g').monitored_pct.sum(); ax = fig.add_subplot(ss)
    ax.barh(range(12), d.monitored_pct, color=[GRP[group(f)] for f in d.feature], edgecolor=INK, linewidth=.6, height=.74)
    for i, v in enumerate(d.monitored_pct): ax.text(v + .25, i, f'{v:.1f}', va='center', ha='left', fontsize=12)
    ax.set_yticks(range(12), [NAMES[f] for f in d.feature]); ax.set_ylim(11.6, -.6); ax.set_xlim(0, 20); ax.set_xticks([0, 5, 10, 15, 20]); style(ax, xlabel='Share of mean |SHAP| (%)')
    ax.legend(handles=[Patch(fc=c, ec=INK, lw=.6, label=f'{g} ({total[g]:.0f}%)') for g, c in GRP.items()], loc='lower right', fontsize=12, handlelength=1, handletextpad=.4, labelspacing=.3, borderpad=.1, frameon=False)


def dependence(f, xlabel, scale=1, log=False, ylabel=False, ticks=None):
    def draw(fig, ss, ctx):
        ax = fig.add_subplot(ss); d = PDP[PDP.feature.eq(f)]; x = 10 ** d.x if log else d.x * scale; c = GRP[group(f)]
        ax.fill_between(x, d.lo * 100, d.hi * 100, color=c, alpha=.35, lw=0); ax.plot(x, d.p * 100, color=INK, lw=1.3)
        ax.plot(x, d.p * 100, ls='', marker='o', ms=3.6, mfc=c, mec=INK, mew=.5)
        if log: ax.set_xscale('log'); ax.minorticks_off()
        if ticks: ax.set_xticks(ticks, [f'{t:,}'.replace('-', '−') for t in ticks])
        ax.set_ylim(0, 13); ax.set_yticks([0, 4, 8, 12]); style(ax, xlabel=xlabel, ylabel='Mean predicted\nrisk (%)' if ylabel or ctx['standalone'] else None)
    return draw


def layout_s7(fig):
    g = fig.add_gridspec(3, 1, height_ratios=[1.35, .8, .8], left=.07, right=.99, top=.985, bottom=.04, hspace=.08)
    a, b = (g[i].subgridspec(1, 3, wspace=.12) for i in (1, 2)); return [g[0]] + [a[i] for i in range(3)] + [b[i] for i in range(3)]


if __name__ == '__main__':
    print(PDP.groupby('feature')[['p', 'lo', 'hi']].agg(['min', 'max']).mul(100).round(1).to_string())
    layout.save_modules([cv_panel('auc', 'AUC', .5, (.3, 1), [.4, .6, .8, 1], True), cv_panel('slope', 'Calibration slope', 1, (-.25, 1.25), [0, .5, 1]), cv_panel('citl', 'Calibration-in-the-large', 0, (-.2, 2.1), [0, 1, 2])],
                        'Fig_S6', 'Fig_S6', layout_s6, figsize_mm=(190, 84), sizes_mm=[(110, 85)] * 3)
    layout.save_modules([importance, dependence('nb_kmcl', 'Neighbour exceedance,\nkernel share (%)', 100, ylabel=True, ticks=[0, 25, 50, 75]), dependence('lpop', 'Service population\n(people)', log=True, ticks=[30, 300, 3000]),
                         dependence('nb_mcl50', 'Neighbour exceedance,\n50 km share (%)', 100, ticks=[0, 20, 40, 60]), dependence('n_wells', 'Wells', ylabel=True, ticks=[0, 1, 2, 3, 4, 5]), dependence('n_treat_plants', 'Treatment plants', ticks=[0, 1, 2, 3]),
                         dependence('lon', 'Longitude (°)', ticks=[-120, -100, -80])], 'Fig_S7', 'Fig_S7', layout_s7, figsize_mm=(190, 190), sizes_mm=[(150, 95)] + [(85, 70)] * 6)
