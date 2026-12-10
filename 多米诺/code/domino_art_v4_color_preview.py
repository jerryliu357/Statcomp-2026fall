"""Color/material preview only: no assignment, SA, TS, or stock optimization.

Run: python -X utf8 -B code/domino_art_v4_color_preview.py
Outputs: results/v4/color/Pikachu/preview/

The five-color image is a nearest-RGB palette illustration. The domino mockups
use fixed horizontal slots and the same illustrative pip pair on every tile.
They are NOT feasible inventory solutions or algorithm benchmark results.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from domino_art_v1 import DOT_POS


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'v4'/'color'/'Pikachu'/'preview'
H, W = 40, 44
CELL = 40
PIP_RADIUS = .075  # fraction of one half-cell; nine pips remain separate
PIP_COLOR = (255, 255, 255)
NAMES = ['Yellow', 'Warm white', 'Red', 'Charcoal', 'Brown']
PALETTE = np.array([(240, 216, 105), (250, 250, 247), (185, 70, 65),
                    (35, 32, 27), (147, 116, 58)], dtype=np.uint8)
PAIRS = {'low': (0, 1), 'medium': (2, 5), 'high': (6, 9)}


def nearest_color(rgb):
    return ((np.asarray(rgb, dtype=float)[..., None, :]-PALETTE.astype(float))**2).sum(-1).argmin(-1)


def tile_image(rgb, pair, cell=CELL, scale=3):
    """Whole-tile background, pure white pips, outer frame and short divider.

    Uses the old renderer's standard pip positions and Style A frame structure.
    Geometry is scaled for a readable high-resolution color material preview.
    """
    s = cell*scale
    im = Image.new('RGB', (2*s, s), tuple(int(x) for x in rgb))
    draw = ImageDraw.Draw(im)
    radius = PIP_RADIUS*s
    for half, digit in enumerate(pair):
        for dx, dy in DOT_POS[digit]:
            x, y = (half+dx)*s, dy*s
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=PIP_COLOR)
    border = max(1, round(.025*s))
    draw.rectangle((0, 0, 2*s-1, s-1), outline=(70, 70, 70), width=border)
    draw.line((s, .18*s, s, .82*s), fill=(100, 100, 100), width=max(1, round(.018*s)))
    return im.resize((2*cell, cell), Image.Resampling.LANCZOS)


def board_image(labels, pair):
    im = Image.new('RGB', (W*CELL, H*CELL), (255, 255, 255))
    templates = [tile_image(rgb, pair) for rgb in PALETTE]
    for r in range(H):
        for c in range(W//2):
            im.paste(templates[int(labels[r, c])], (2*c*CELL, r*CELL))
    return im


def figure_row(images, titles, path, heading, note, figsize=(15, 5.8)):
    fig, axes = plt.subplots(1, len(images), figsize=figsize)
    axes = np.atleast_1d(axes)
    for ax, im, title in zip(axes, images, titles):
        ax.imshow(im, interpolation='nearest' if isinstance(im, np.ndarray) else 'antialiased')
        ax.set_title(title, fontsize=12, pad=12)
        ax.axis('off')
    fig.suptitle(heading, fontsize=16, y=.98)
    fig.text(.5, .035, note, ha='center', va='bottom', fontsize=10, color='#444444')
    fig.subplots_adjust(left=.015, right=.985, top=.85, bottom=.12, wspace=.07)
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


def swatches(pixel_counts):
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    fig, axes = plt.subplots(5, 5, figsize=(12, 8.2))
    for row, (rgb, name) in enumerate(zip(PALETTE, NAMES)):
        for col, pair in enumerate(pairs):
            ax = axes[row, col]
            ax.imshow(tile_image(rgb, pair, cell=100), interpolation='antialiased')
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(f'{pair[0]} | {pair[1]}', fontsize=13, pad=10)
            if col == 0:
                hex_color = '#'+''.join(f'{v:02X}' for v in rgb)
                ax.set_ylabel(f'{name}\n{hex_color}\n{100*pixel_counts[row]/(H*W):.2f}% of target',
                              rotation=0, ha='right', va='center', labelpad=13, fontsize=10)
    fig.suptitle('Five Body Colors + Pure White Pips', fontsize=17, y=.975)
    fig.text(.5, .03, 'Material swatches only | Percentages: nearest-palette pixels at 40 x 44 | No stock allocation',
             ha='center', fontsize=10, color='#444444')
    fig.subplots_adjust(left=.16, right=.985, top=.87, bottom=.10, hspace=.30, wspace=.12)
    fig.savefig(OUT/'palette_white_pips_Pikachu.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = Image.open(ROOT/'figures'/'Pikachu.png').convert('RGBA')
    background = Image.new('RGBA', raw.size, (255, 255, 255, 255))
    background.alpha_composite(raw)
    original = background.convert('RGB')
    resized = original.resize((W, H), Image.Resampling.LANCZOS)
    target = np.asarray(resized, dtype=float)
    pixel_labels = nearest_color(target)
    simplified = PALETTE[pixel_labels]
    # One body color for both ends of each horizontal tile. No pip selection.
    tile_means = target.reshape(H, W//2, 2, 3).mean(axis=2)
    tile_labels = nearest_color(tile_means)
    pixel_counts = np.bincount(pixel_labels.ravel(), minlength=len(PALETTE))
    tile_counts = np.bincount(tile_labels.ravel(), minlength=len(PALETTE))
    assert int(pixel_counts.sum()) == 1760 and int(tile_counts.sum()) == 880
    assert all(0 <= d <= 9 for p in PAIRS.values() for d in p)

    original.save(OUT/'original_Pikachu.png')
    resized.save(OUT/'target_40x44_Pikachu.png')
    Image.fromarray(simplified).resize((W*CELL, H*CELL), Image.Resampling.NEAREST).save(OUT/'five_color_target_Pikachu.png')
    boards = {name: board_image(tile_labels, pair) for name, pair in PAIRS.items()}
    for name, im in boards.items():
        im.save(OUT/f'mockup_horizontal_{name}_Pikachu.png')
    swatches(pixel_counts)
    figure_row([original, simplified, boards['medium']],
               ['Original', 'Five-color target (40 x 44)', 'Horizontal material mockup: every tile [2 | 5]'],
               OUT/'overview_color_preview_Pikachu.png', 'Pikachu - Color and Material Preview',
               'Color mapping only. Fixed horizontal layout; illustrative pips. No matching, search, or inventory constraints.')
    figure_row([boards[k] for k in PAIRS],
               [f'{name.title()} pip density: every tile [{a} | {b}]' for name, (a, b) in PAIRS.items()],
               OUT/'pip_density_preview_Pikachu.png', 'Same Colors and Layout - Different White Pip Densities',
               'These are display samples, not optimized solutions. No stock or purchase counts have been assigned.')
    r0, r1, c0, c1 = 8, 21, 2, 24
    crops = [im.crop((c0*CELL, r0*CELL, c1*CELL, r1*CELL)) for im in boards.values()]
    figure_row(crops, ['Low: [0 | 1]', 'Medium: [2 | 5]', 'High: [6 | 9]'],
               OUT/'face_detail_white_pips_Pikachu.png', 'Face Detail - White Pips on Colored Bodies',
               'Identical crop and body colors in every panel. Pip counts are illustrative, not selected by an algorithm.',
               figsize=(15, 4.8))

    samples = []
    for rgb, name, pixels, tiles in zip(PALETTE, NAMES, pixel_counts, tile_counts):
        means = {str(d): np.asarray(tile_image(rgb, (d, d), cell=100), dtype=float).mean(axis=(0, 1)).tolist()
                 for d in range(10)}
        samples.append(dict(name=name, rgb=rgb.tolist(), target_pixels=int(pixels),
                            target_pixel_fraction=float(pixels/(H*W)), illustrative_horizontal_tiles=int(tiles),
                            rendered_mean_rgb_by_digit=means))
    report = dict(stage='render_only_preview', algorithms_run=[], image='Pikachu.png', grid=[H,W],
                  palette_selection='manual; same five RGB colors used in preliminary discussion',
                  color_mapping='nearest RGB; horizontal mockups use the mean of the two target cells',
                  pips_rgb=list(PIP_COLOR), pip_radius_fraction=PIP_RADIUS, illustrative_pairs=PAIRS,
                  inventory_constraints_applied=False, purchase_optimization_applied=False,
                  note='Mockups repeat one pip pair on all tiles. They are not feasible inventory solutions or benchmark results.',
                  colors=samples)
    (OUT/'preview_metadata.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    np.savez_compressed(OUT/'preview_inputs.npz', target_rgb=target, palette=PALETTE,
                        pixel_labels=pixel_labels, horizontal_tile_labels=tile_labels)
    print('PREVIEW ONLY: no Hungarian, SA, TS, or stock optimization.', flush=True)
    for row in samples:
        print(f"{row['name']}: {100*row['target_pixel_fraction']:.2f}% target pixels; "
              f"{row['illustrative_horizontal_tiles']} horizontal mockup tiles", flush=True)
    print('Saved:', OUT, flush=True)


if __name__ == '__main__':
    main()
