"""Remove unused white space between the panels of a combined figure (revision, December 2026).

Panels are read from their rendered outer boxes (tick labels, axis labels, legends and colour bars included). Rows are
restacked with one constant gap and the canvas height is reduced accordingly; side-by-side panels are widened until only the
panel-letter gutter separates them. Axis labels longer than their axis are wrapped so that they cannot run into the next row.
`ROW_SCALE` lists the few rows whose height was changed. Set FIG_COMPACT=0 to reproduce the earlier spacing.
"""
import os
import numpy as np
from matplotlib.axes import Axes
from matplotlib.transforms import Bbox

ROW_GAP_MM = 2.2      # between complete rows
STRIP_GAP_MM = 1.2    # between a shared legend or colour bar and the row it belongs to
COL_GAP_MM = 1.2      # clear space left of the panel-letter gutter
ROW_SCALE = {}        # filled below: figure stem -> multipliers for data rows, top to bottom
ROW_SCALE.update({'Fig1_monitoring_gap': [1, 1.10, .92, .92], 'Fig_2': [.92, 1.14, 1], 'Fig4_census_validation': [1, 1, 1.12],
                  'Fig_7': [.95, .95, 1], 'FigS2_design_sensitivity': [.95, 1, 1.22], 'Fig_S5': [1, .9, 1.12], 'Fig_S4': [1, .9, 1]})


def _wrap(text):
    if '\n' in text or ' ' not in text: return text
    cut = min((i for i, ch in enumerate(text) if ch == ' '), key=lambda i: abs(i - len(text) / 2)); return text[:cut] + '\n' + text[cut + 1:]


def tidy_labels(fig):
    """Small label pads; labels longer than their axis are wrapped once."""
    fig.draw_without_rendering(); rd = fig.canvas.get_renderer(); changed = []
    for ax in fig.findobj(Axes):
        if not ax.axison or not ax.get_visible(): continue
        box = ax.get_window_extent(rd)
        for axis, length in [(ax.xaxis, box.width), (ax.yaxis, box.height)]:
            lab = axis.label
            if not lab.get_text(): continue
            axis.labelpad = min(axis.labelpad, 3) if '\n' not in lab.get_text() or axis is ax.xaxis else 5; e = lab.get_window_extent(rd); size = e.width if axis is ax.xaxis else e.height
            if size > length * 1.06 and _wrap(lab.get_text()) != lab.get_text(): changed.append(lab.get_text()); axis.labelpad = 3 if axis is ax.xaxis else 5; lab.set_text(_wrap(lab.get_text())); lab.set_linespacing(1.42)
    return changed


def _full_box(fig, panel_bbox, axes, rd):
    """Layout box plus the complete axis labels (Matplotlib ignores their overhang)."""
    b = panel_bbox(fig, axes, rd); inv = fig.transFigure.inverted(); boxes = [b]
    for a in axes:
        if a.axison and a.get_visible(): boxes += [l.get_window_extent(rd).transformed(inv) for l in (a.xaxis.label, a.yaxis.label) if l.get_text() and l.get_visible()]
    return Bbox.union(boxes)


def _items(fig, panel_bbox):
    fig.draw_without_rendering(); rd = fig.canvas.get_renderer(); used = set(); out = []
    for r in getattr(fig, '_panel_records', []): used |= set(r['axes']); out.append(dict(kind='panel', rec=r, axes=r['axes'], box=_full_box(fig, panel_bbox, r['axes'], rd)))
    for a in fig.axes:
        if a in used or not a.get_visible(): continue
        lg = a.get_legend(); out.append(dict(kind='strip', rec=None, axes=[a], box=lg.get_window_extent(rd).transformed(fig.transFigure.inverted()) if lg and not a.axison else panel_bbox(fig, [a], rd)))
    return out


def _rows(items):
    rows = []
    for it in sorted(items, key=lambda i: -i['box'].y1):
        for r in rows:
            y0 = min(i['box'].y0 for i in r); y1 = max(i['box'].y1 for i in r); ov = min(y1, it['box'].y1) - max(y0, it['box'].y0)
            if ov > .35 * min(y1 - y0, it['box'].height): r.append(it); break
        else: rows.append([it])
    return rows


def widen_columns(fig, panel_bbox, letter_pt):
    W = fig.get_size_inches()[0] * 72; gutter = (letter_pt * .62 + 6 + COL_GAP_MM / 25.4 * 72) / W; changed = False
    for row in _rows([i for i in _items(fig, panel_bbox) if i['kind'] == 'panel']):
        row = sorted(row, key=lambda i: i['box'].x0)
        for a, b in zip(row, row[1:]):
            if b['box'].x0 < a['box'].x1: continue
            free = (b['box'].x0 - a['box'].x1) - gutter
            if abs(free) > 1.2 / W:
                ta, tb = a['rec']['target'], b['rec']['target']; share = a['box'].width / (a['box'].width + b['box'].width)
                a['rec']['target'] = Bbox.from_extents(ta.x0, ta.y0, a['box'].x1 + free * share, ta.y1)
                b['rec']['target'] = Bbox.from_extents(b['box'].x0 - free * (1 - share), tb.y0, tb.x1, tb.y1); changed = True
    return changed


def stack_rows(fig, panel_bbox, stem):
    w, h = fig.get_size_inches(); items = _items(fig, panel_bbox); rows = _rows(items); scale = list(ROW_SCALE.get(stem, [])); ext = []
    for r in rows:
        strip = all(i['kind'] == 'strip' for i in r); s = 1 if strip or not scale else scale.pop(0)
        y0 = min(i['box'].y0 for i in r) * h; y1 = max(i['box'].y1 for i in r) * h; ext.append((y0, y1, strip, s))
    gaps = [(STRIP_GAP_MM if (ext[k][2] or ext[k + 1][2]) else ROW_GAP_MM) / 25.4 for k in range(len(ext) - 1)]
    pad = .02; H = sum((b - a) * s for a, b, _, s in ext) + sum(gaps) + 2 * pad; top = H - pad; pos = []
    for k, r in enumerate(rows):
        y0, y1, strip, s = ext[k]
        for it in r:
            for a in it['axes']:
                p = a.get_position(original=True); pos.append((a, p.x0, (top - (y1 - p.y0 * h) * s) / H, p.width, p.height * h * s / H))
            if it['rec'] is not None:
                t = it['rec']['target']; it['rec']['target'] = Bbox.from_extents(t.x0, (top - (y1 - it['box'].y0 * h) * s) / H, t.x1, (top - (y1 - it['box'].y1 * h) * s) / H)
        top -= (y1 - y0) * s + (gaps[k] if k < len(gaps) else 0)
    before = [round((ext[k][0] - ext[k + 1][1]) * 25.4, 2) for k in range(len(ext) - 1)]
    fig.set_size_inches(w, H)
    for a, x, y, ww, hh in pos: a.set_axes_locator(None); a.set_position([x, y, ww, hh], which='both')
    return dict(height_mm=[round(h * 25.4, 1), round(H * 25.4, 1)], row_gaps_before_mm=before, row_gaps_after_mm=[round(g * 25.4, 2) for g in gaps])


def compact(fig, refine, panel_bbox, letter_pt, stem=''):
    """Full pass used by figstyle._export for combined figures."""
    report = refine(fig)
    if os.environ.get('FIG_COMPACT', '1') == '0': return report, None
    wrapped = tidy_labels(fig); report = refine(fig)
    for _ in range(2):
        if not widen_columns(fig, panel_bbox, letter_pt): break
        report = refine(fig)
    wrapped += tidy_labels(fig); report = refine(fig); info = stack_rows(fig, panel_bbox, stem); report = refine(fig)
    # a second pass removes the small differences left by rescaled rows
    scale = ROW_SCALE.pop(stem, None); second = stack_rows(fig, panel_bbox, stem)
    if scale: ROW_SCALE[stem] = scale
    fig.draw_without_rendering(); rd = fig.canvas.get_renderer(); by = {r['key']: r for r in getattr(fig, '_panel_records', [])}
    for r in report: b = panel_bbox(fig, by[r['panel']]['axes'], rd); r['outer'] = list(b.extents); r['target'] = list(b.extents)
    info.update(height_mm=[info['height_mm'][0], second['height_mm'][1]], wrapped_labels=wrapped); return report, info
