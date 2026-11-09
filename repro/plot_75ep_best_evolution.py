#!/usr/bin/env python3
"""CPU-only, fixed-sample comparison of 50-epoch and 75-epoch selected bests."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.plot_50ep_comparison import (
    clean_image_axes, configure_style, load_inputs, plt, rgb, sha256,
    target_image,
)

EXP = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=EXP/'training_review_75ep_20261107')
    args = parser.parse_args()
    configure_style()
    args.outdir.mkdir(parents=True, exist_ok=True)
    directories = {
        50: EXP/'comparison_matched_50ep_20261106/best',
        75: EXP/'comparison_matched_75ep_20261107/best',
    }
    records = {epoch: load_inputs(path) for epoch, path in directories.items()}
    old, new = records[50], records[75]
    assert old[2]['filenames'] == new[2]['filenames']
    assert np.array_equal(old[2]['images'], new[2]['images'])
    assert np.array_equal(old[2]['masks'], new[2]['masks'])
    for key in ('samples', 'batch_size', 'val_seed', 'precision', 'mask_sha256',
                'partition_sha256', 'validation_names_sha256'):
        assert old[3][key] == new[3][key], key
    indices = list(range(4))
    fig, axes = plt.subplots(4, 6, figsize=(14.8, 12.3), layout='constrained')
    for rank, index in enumerate(indices):
        target = target_image(new[2], index)
        masked = np.where(new[2]['masks'][index], .5, target)
        panels = [target, masked, old[2]['baseline'][index], new[2]['baseline'][index],
                  old[2]['dynamic'][index], new[2]['dynamic'][index]]
        titles = [f"原图 · {new[1][index]['filename']}", '输入 · 75% patch遮挡']
        for method, label, epoch in [('baseline', '原版', 50), ('baseline', '原版', 75),
                                     ('dynamic', '动态版', 50), ('dynamic', '动态版', 75)]:
            row = records[epoch][1][index]
            count = 512 if method == 'baseline' else row['gaussian_count']
            titles.append(f"{label} · {epoch}轮内best\nMSE={row[method+'_mse']:.5f} · K={count}")
        for column, (panel, title) in enumerate(zip(panels, titles)):
            axis = axes[rank, column]
            axis.imshow(rgb(panel), interpolation='nearest')
            axis.set_title(title, fontsize=10, pad=6)
            clean_image_axes(axis)
    fig.suptitle('追加25轮带来的变化 · 两种方案各自的50轮best与75轮best', fontsize=17)
    fig.supxlabel('固定展示验证集前4张，未按效果挑选；每行四个模型使用完全相同的图片和遮挡。\n'
                  'MSE由原始float32输出计算；可视化缓存为float16并裁剪显示。best由训练监控选择。',
                  fontsize=10)
    artifacts = {}
    for ext in ('png', 'pdf'):
        path = args.outdir/f'best_50_to75_reconstructions.{ext}'
        fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=.18)
        artifacts[ext] = str(path)
    plt.close(fig)
    sample_rows = []
    for index in indices:
        row = {'filename': new[1][index]['filename']}
        for epoch in (50, 75):
            for key in ('baseline_mse', 'dynamic_mse', 'gaussian_count'):
                row[f'{key}_{epoch}'] = records[epoch][1][index][key]
        sample_rows.append(row)
    manifest = dict(
        same_images=True, same_masks=True, only_best_checkpoints=True,
        selection='first four validation images in the original fixed order; no outcome-based selection',
        samples=sample_rows, artifacts=artifacts,
        metric='original float32 rendered full-image RGB MSE, before display clipping',
        source_sha256=sha256(Path(__file__)),
        input_sha256={str(path/name): sha256(path/name)
                      for path in directories.values()
                      for name in ('summary.json', 'per_image.csv', 'visual_data.npz')},
        notes=['Initialization and pretraining exposure differ between the two methods.',
               'These validation images were also used to select best; this is not independent test evidence.',
               'The 75-epoch best need not come from the final epoch.'],
    )
    (args.outdir/'best_evolution_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
