"""SI Fig. S3 = interval/completion panels a-d (base plotting code, FigS3_partA) stacked above the completion and
inference panels e-j (method renderer, FigS3_partB). Both parts are drawn at their final physical size; stacking keeps
the PDF vector (no rescaling) and joins the 600 dpi PNGs pixel for pixel. Standalone subfigures are copied with the
merged letters.

Render the parts first in one work folder:
    python plotting/refine_jhm_figures.py --only S3M                         (ANCHOR_WORKDIR=<work>)
    python -m strengthening.method.render_method_figures --only merged-si    (ANCHOR_WORKDIR=<work>)
then: python compose_si_fig3.py --work <work> --out <folder for Fig_S3>
"""
from pathlib import Path
import argparse, shutil
import fitz
from PIL import Image, PngImagePlugin

META = {'Author': 'CHONG LIU', 'Creator': 'CHONG LIU', 'Producer': 'CHONG LIU'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    A = a.work / 'figures/FigS3_partA'; B = a.work / 'figures/FigS3_partB'
    out = a.out; (out / 'subfigures').mkdir(parents=True, exist_ok=True)
    # PNG: left-aligned, same 600 dpi grid
    ia = Image.open(A / 'FigS3_partA.png').convert('RGB'); ib = Image.open(B / 'FigS3_partB.png').convert('RGB')
    canvas = Image.new('RGB', (max(ia.width, ib.width), ia.height + ib.height), 'white')
    canvas.paste(ia, (0, 0)); canvas.paste(ib, (0, ia.height))
    info = PngImagePlugin.PngInfo()
    for k, v in META.items(): info.add_text(k, v)
    canvas.save(out / 'Fig_S3.png', dpi=(600, 600), pnginfo=info)
    # PDF: both parts placed as vector content on one page
    da, db = fitz.open(A / 'FigS3_partA.pdf'), fitz.open(B / 'FigS3_partB.pdf')
    ra, rb = da[0].rect, db[0].rect
    doc = fitz.open(); page = doc.new_page(width=max(ra.width, rb.width), height=ra.height + rb.height)
    page.show_pdf_page(fitz.Rect(0, 0, ra.width, ra.height), da, 0)
    page.show_pdf_page(fitz.Rect(0, ra.height, rb.width, ra.height + rb.height), db, 0)
    doc.set_metadata({'author': META['Author'], 'creator': META['Creator'], 'producer': META['Producer'], 'title': 'Fig. S3'})
    doc.save(out / 'Fig_S3.pdf', garbage=3, deflate=True)
    # standalone panels keep their independent drawings; only the names follow the merged letters
    for src, stem in [(A, 'FigS3_partA'), (B, 'FigS3_partB')]:
        for f in sorted((src / 'subfigures').glob(stem + '_*')):
            shutil.copy2(f, out / 'subfigures' / f.name.replace(stem, 'Fig_S3'))
    (out / 'subfigures/README.md').write_text(
        'Each semantic panel is independently redrawn by its source builder, including its own reading-essential legend. '
        'These files are not crops. Panels a-d come from the interval/completion builders and e-j from the completion and '
        'inference builders.\n', encoding='utf-8')
    print('Fig_S3', canvas.size, 'mm', round(canvas.width / 600 * 25.4), round(canvas.height / 600 * 25.4))


if __name__ == '__main__':
    main()
