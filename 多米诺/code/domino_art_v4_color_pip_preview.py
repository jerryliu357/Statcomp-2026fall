"""Compare 11% and legacy 2/14 (~14.3%) pip radii with NO white-body tiles.

This is material/appearance exploration, not an inventory-feasible solution.
A local nearest-template lookup at the larger radius supplies illustrative
colors and digits. Both panels reuse exactly those colors, digits and slots.
No Hungarian matching, SA, TS, procurement search, or set allocation is run.

Run: python -X utf8 -B code/domino_art_v4_color_pip_preview.py
"""
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
import domino_art_v4_color_preview as base
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'v4'/'color'/'Pikachu'/'preview_no_white_11_14p3'
H, W, CELL = 40, 44, 40
PALETTE = base.PALETTE[[0, 2, 3, 4]]
NAMES = [base.NAMES[i] for i in [0, 2, 3, 4]]
RADII = {'11': .11, '14p3': 2/14}
DOT_POS = base.DOT_POS


def render_tile(rgb, pair, radius, cell=CELL, scale=4, return_mask=False):
    s = cell*scale
    im = Image.new('RGB', (2*s, s), tuple(int(x) for x in rgb))
    mask = Image.new('L', im.size, 0)
    draw, md = ImageDraw.Draw(im), ImageDraw.Draw(mask)
    rr = radius*s
    for half, digit in enumerate(pair):
        for dx, dy in DOT_POS[digit]:
            x, y = (half+dx)*s, dy*s
            box = (x-rr, y-rr, x+rr, y+rr)
            draw.ellipse(box, fill=(255, 255, 255))
            md.ellipse(box, fill=255)
    border = max(1, round(.025*s))
    divider = max(1, round(.018*s))
    frame = (0, 0, 2*s-1, s-1)
    middle = (s, .18*s, s, .82*s)
    draw.rectangle(frame, outline=(70, 70, 70), width=border)
    draw.line(middle, fill=(100, 100, 100), width=divider)
    md.rectangle(frame, outline=0, width=border)
    md.line(middle, fill=0, width=divider)
    coverage = float(np.asarray(mask, dtype=float).mean()/255)
    im = im.resize((2*cell, cell), Image.Resampling.LANCZOS)
    return (im, coverage) if return_mask else im


def make_preview_layout(target):
    """Local material quantization with unlimited copies; no stock assignment.

    The two ends must share a body color. Digits are chosen independently for
    each end, using mean RGB measured from rendered templates at r=2/14.
    """
    lut = np.empty((4, 10, 2, 3))
    for c, rgb in enumerate(PALETTE):
        for d in range(10):
            a = np.asarray(render_tile(rgb, (d, d), RADII['14p3']), dtype=float)
            lut[c, d] = a.reshape(CELL, 2, CELL, 3).mean(axis=(0, 2))
    targets = target.reshape(-1, 2, 3)
    end_costs, end_digits = [], []
    for end in range(2):
        errors = ((targets[:, end, None, None, :]-lut[None, :, :, end, :])**2).sum(axis=-1)
        end_costs.append(errors.min(axis=2))
        end_digits.append(errors.argmin(axis=2))
    colors = (end_costs[0]+end_costs[1]).argmin(axis=1)
    digits = np.stack([a[np.arange(len(colors)), colors] for a in end_digits], axis=1)
    return colors.reshape(H, W//2), digits.reshape(H, W//2, 2), lut


def render_board(colors, digits, radius):
    im = Image.new('RGB', (W*CELL, H*CELL))
    cache = {}
    for r in range(H):
        for c in range(W//2):
            ci = int(colors[r, c]); pair = tuple(int(d) for d in digits[r, c])
            key = (ci, pair)
            if key not in cache:
                cache[key] = render_tile(PALETTE[ci], pair, radius)
            im.paste(cache[key], (2*c*CELL, r*CELL))
    return im


def material_sheet():
    pairs = [(0, 0), (3, 3), (6, 6), (9, 9)]
    fig, axes = plt.subplots(4, 8, figsize=(17, 7.2))
    for row, (name, rgb) in enumerate(zip(NAMES, PALETTE)):
        for group, (key, radius) in enumerate(RADII.items()):
            for j, pair in enumerate(pairs):
                ax = axes[row, 4*group+j]
                ax.imshow(render_tile(rgb, pair, radius, cell=90))
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values(): spine.set_visible(False)
                if row == 0: ax.set_title(f'{pair[0]} | {pair[1]}', fontsize=11)
                if group == 0 and j == 0:
                    ax.set_ylabel(name, rotation=0, ha='right', va='center', labelpad=10, fontsize=12)
    fig.suptitle('Colored Bodies + Larger White Pips (No White-body Tiles)', fontsize=17, y=.97)
    fig.text(.31, .885, 'Radius = 11% of cell width', ha='center', fontsize=13)
    fig.text(.755, .885, 'Radius = 14.3% (legacy nominal ratio)', ha='center', fontsize=13)
    fig.text(.5, .035, 'Same body colors, frame and pip positions. Larger radii may join neighboring pips.',
             ha='center', fontsize=10, color='#444444')
    fig.subplots_adjust(left=.09, right=.985, top=.79, bottom=.105, wspace=.14, hspace=.40)
    fig.savefig(OUT/'material_comparison_11_14p3.png', dpi=180, facecolor='white')
    plt.close(fig)


def effective_color_sheet():
    fig, axes = plt.subplots(4, 4, figsize=(12, 7))
    reports = []
    for row, (name, rgb) in enumerate(zip(NAMES, PALETTE)):
        entry = dict(color=name, rgb=rgb.tolist(), radii={})
        for group, (key, radius) in enumerate(RADII.items()):
            im, coverage = render_tile(rgb, (9, 9), radius, return_mask=True)
            mean = np.asarray(im, dtype=float).mean(axis=(0, 1))
            axes[row, 2*group].imshow(im)
            axes[row, 2*group+1].imshow(np.tile(mean.astype(np.uint8), (40, 80, 1)))
            entry['radii'][key] = dict(visible_white_pip_area_fraction=coverage,
                                      mean_rendered_rgb=mean.tolist())
            if row == 0:
                label = '11%' if key == '11' else '14.3%'
                axes[row, 2*group].set_title(f'{label}: [9 | 9] tile', fontsize=12)
                axes[row, 2*group+1].set_title(f'{label}: mean color', fontsize=12)
            if group == 0:
                axes[row, 0].set_ylabel(name, rotation=0, ha='right', va='center', labelpad=10)
        reports.append(entry)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.suptitle('How Close Does a [9 | 9] Tile Get to White?', fontsize=17, y=.97)
    fig.text(.5, .03, 'Mean color includes white pips, body, frame and divider. Pure white is the page background.',
             ha='center', fontsize=10, color='#444444')
    fig.subplots_adjust(left=.12, right=.98, top=.85, bottom=.10, wspace=.18, hspace=.38)
    fig.savefig(OUT/'double9_effective_colors.png', dpi=180, facecolor='white')
    plt.close(fig)
    return reports


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = Image.open(ROOT/'figures'/'Pikachu.png').convert('RGBA')
    canvas = Image.new('RGBA', raw.size, (255, 255, 255, 255)); canvas.alpha_composite(raw)
    original = canvas.convert('RGB')
    target = np.asarray(original.resize((W, H), Image.Resampling.LANCZOS), dtype=float)
    colors, digits, lut = make_preview_layout(target)
    assert colors.shape == (40, 22) and digits.shape == (40, 22, 2)
    assert colors.min() >= 0 and colors.max() < 4 and digits.min() >= 0 and digits.max() <= 9
    boards = {key: render_board(colors, digits, radius) for key, radius in RADII.items()}
    for key, im in boards.items(): im.save(OUT/f'mockup_no_white_radius_{key}_Pikachu.png')
    base.figure_row([original, boards['11'], boards['14p3']],
                    ['Original', 'No white bodies | Pip radius 11%', 'No white bodies | Pip radius 14.3%'],
                    OUT/'overview_no_white_11_14p3_Pikachu.png', 'Pikachu - Larger White Pips, Colored Bodies Only',
                    'Same colors, digits and horizontal layout; only pip size changes. Material illustration without inventory limits.')
    crops = [im.crop((2*CELL, 8*CELL, 24*CELL, 21*CELL)) for im in boards.values()]
    base.figure_row(crops, ['Pip radius 11%', 'Pip radius 14.3%'],
                    OUT/'face_detail_11_14p3_Pikachu.png', 'Same Face Region - Pip Size Comparison',
                    'Every background cell is tiled. Colors and digits come from a local material lookup, not inventory matching.',
                    figsize=(12, 5))
    material_sheet()
    reports = effective_color_sheet()
    color_counts = np.bincount(colors.ravel(), minlength=4)
    bg_mask = (target.min(axis=2)>245).reshape(H, W//2, 2).all(axis=2)
    counts = {name: int(n) for name, n in zip(NAMES, color_counts)}
    metadata = dict(stage='appearance_preview_only', formal_optimizers_run=[],
                    colors=NAMES, palette=PALETTE.tolist(), pip_color=[255,255,255], radii=RADII,
                    grid=[H,W], total_illustrative_tiles=880, includes_white_body=False,
                    layout='fixed horizontal; every cell including background is covered',
                    material_lookup='independent nearest rendered mean-RGB templates; unlimited copies; reference radius 2/14',
                    comparison_control='identical body colors, digits and tile layout across both radii',
                    no_inventory_constraints=True, purchase_sets_not_computed=True,
                    illustrative_color_counts=counts, double9_material_measurements=reports,
                    near_white_target_tiles=int(bg_mask.sum()),
                    double9_on_near_white_tiles=int(((digits==9).all(axis=2)&bg_mask).sum()),
                    legacy_note='14.3% matches old nominal 2/14 radius; high-resolution rasterization and thin color-preview frames differ from the old 14-pixel renderer.')
    (OUT/'preview_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    np.savez_compressed(OUT/'preview_layout.npz', target_rgb=target, color_indices=colors,
                        digits=digits, palette=PALETTE, mean_rgb_templates=lut)
    print('APPEARANCE ONLY: local template lookup; no Hungarian / SA / TS / purchasing optimization.')
    print('Color counts (illustrative, unlimited copies):', counts)
    for report in reports:
        print(report['color'], {key: dict(white_area=round(d['visible_white_pip_area_fraction'],4),
                                         mean_rgb=[round(x,1) for x in d['mean_rendered_rgb']])
                                for key,d in report['radii'].items()})
    print('Near-white target tiles:', int(bg_mask.sum()), '; double-nine:', metadata['double9_on_near_white_tiles'])
    print('Saved:', OUT)


if __name__ == '__main__':
    main()
