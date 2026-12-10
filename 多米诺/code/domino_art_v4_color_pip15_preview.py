"""Appearance-only 14.3% vs 15% white-pip comparison; old files are read-only.

Reuses the previous illustrative layout and numbers WITHOUT recalculating any
assignment, tiling, color selection, or procurement. All backgrounds are tiled.
The source illustration assumes unlimited template copies, not feasible stock.
"""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import domino_art_v4_color_pip_preview as prev
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'v4'/'color'/'Pikachu'/'preview_radius15'
RADII = {'14p3': 2/14, '15': .15}


def sample_sheet():
    pairs = [(3, 3), (6, 6), (9, 9)]
    fig, axes = plt.subplots(4, 6, figsize=(15, 7))
    for row, (name, rgb) in enumerate(zip(prev.NAMES, prev.PALETTE)):
        for group, radius in enumerate(RADII.values()):
            for j, pair in enumerate(pairs):
                ax = axes[row, 3*group+j]
                ax.imshow(prev.render_tile(rgb, pair, radius, cell=90))
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values(): spine.set_visible(False)
                if row == 0: ax.set_title(f'{pair[0]} | {pair[1]}', fontsize=12)
                if group == j == 0:
                    ax.set_ylabel(name, rotation=0, ha='right', va='center', labelpad=12, fontsize=12)
    fig.suptitle('Colored Bodies + White Pips - Radius 14.3% vs 15%', fontsize=17, y=.975)
    fig.text(.31, .89, '14.3% of cell width', ha='center', fontsize=14)
    fig.text(.76, .89, '15% of cell width', ha='center', fontsize=14)
    fig.text(.5, .035, 'Same base colors and pip positions. Frames and dividers are unchanged.', ha='center', fontsize=10)
    fig.subplots_adjust(left=.09, right=.985, top=.79, bottom=.105, wspace=.13, hspace=.36)
    fig.savefig(OUT/'material_comparison_14p3_15.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    source = prev.OUT/'preview_layout.npz'
    with np.load(source, allow_pickle=False) as data:
        colors, digits = data['color_indices'].copy(), data['digits'].copy()
        palette = data['palette'].copy()
    assert np.array_equal(palette, prev.PALETTE)
    assert colors.shape == (40, 22) and digits.shape == (40, 22, 2)
    OUT.mkdir(parents=True, exist_ok=True)
    boards = {key: prev.render_board(colors, digits, radius) for key, radius in RADII.items()}
    for key, im in boards.items(): im.save(OUT/f'mockup_radius_{key}_Pikachu.png')
    raw = Image.open(ROOT/'figures'/'Pikachu.png').convert('RGBA')
    canvas = Image.new('RGBA', raw.size, (255, 255, 255, 255)); canvas.alpha_composite(raw)
    original = canvas.convert('RGB')
    prev.base.figure_row([original, *boards.values()], ['Original', 'White-pip radius 14.3%', 'White-pip radius 15%'],
                         OUT/'overview_14p3_15_Pikachu.png', 'Pikachu - White-pip Size Comparison',
                         'Same colored tiles, numbers and horizontal layout. Appearance preview only; no stock or purchasing optimization.')
    crops = [im.crop((2*prev.CELL, 8*prev.CELL, 24*prev.CELL, 21*prev.CELL)) for im in boards.values()]
    prev.base.figure_row(crops, ['White-pip radius 14.3%', 'White-pip radius 15%'],
                         OUT/'face_detail_14p3_15_Pikachu.png', 'Face Detail - Identical Tile Layout and Numbers',
                         'Every cell, including the background, contains a colored-body tile. No white-body tiles.', figsize=(12, 5))
    sample_sheet()
    reports = []
    for name, rgb in zip(prev.NAMES, prev.PALETTE):
        row = dict(color=name, rgb=rgb.tolist(), radii={})
        for key, radius in RADII.items():
            im, coverage = prev.render_tile(rgb, (9, 9), radius, return_mask=True)
            row['radii'][key] = dict(visible_white_pip_area_fraction=coverage,
                                    mean_double9_rgb=np.asarray(im, dtype=float).mean(axis=(0,1)).tolist())
        reports.append(row)
    metadata = dict(stage='appearance_preview_only', algorithms_run=[], radii=RADII,
                    source_layout=str(source.relative_to(ROOT)),
                    comparison='identical colors, digits, tile layout, frame, divider; only pip radius changes',
                    inventory_constraints_applied=False, purchase_sets_not_computed=True,
                    includes_white_body=False, grid=[40,44], tile_count=880, materials=reports)
    (OUT/'preview_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    for row in reports:
        print(row['color'], {key: dict(white_area=round(v['visible_white_pip_area_fraction'],4),
                                      mean_rgb=[round(x,2) for x in v['mean_double9_rgb']])
                             for key,v in row['radii'].items()})
    print('PREVIEW ONLY: reused layout; no new matching, search, or purchasing optimization.')
    print('Saved:', OUT)


if __name__ == '__main__':
    main()
