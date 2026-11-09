#!/usr/bin/env python3
"""Compose cached validation renders; no model loads, inference, or CUDA access."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from io import BytesIO
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments')
RUNS = [
    ('baseline_b32', '原版 GMAE · batch32', 'paper_recipe_200ep_20261107/baseline_200ep_seed44_b32'),
    ('dynamic_b32', '旧 dynamic · batch32', 'paper_recipe_200ep_20261107/dynamic_200ep_seed44_b32'),
    ('dynamic_b64', 'dynamic · batch64', 'dynamic_gpu1_batch_20261108/dynamic_200ep_seed44_b64'),
]
FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({'font.family': [font_manager.FontProperties(fname=FONT).get_name(), 'DejaVu Sans'],
    'axes.unicode_minus': False, 'font.size': 10, 'figure.facecolor': 'white',
    'savefig.facecolor': 'white', 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})

data = []
for key, label, relative in RUNS:
    run = ROOT / relative
    config = json.loads((run / 'config.json').read_text())
    raw = (run / 'events.jsonl').read_bytes()
    raw = raw[:raw.rfind(b'\n') + 1]
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    validations = [row for row in rows if row.get('event') == 'validation']
    names = json.loads((run / 'validation_filenames.json').read_text())
    data.append(dict(key=key, label=label, run=run, config=config, names=names,
        best=min(validations, key=lambda row: row['full_image_mse']), latest=validations[-1]))
assert all(item['names'] == data[0]['names'] for item in data)
created = datetime.now(timezone(timedelta(hours=8)))
report = dict(created_at=created.isoformat(), selection='first four validation filenames, no quality selection',
    filenames=data[0]['names'][:4], test_used=False, cuda_access=False, inference=False,
    source='original PNG files written by active validation loops; 8-bit display caches',
    metric='256-image validation full-image RGB MSE from original log, not recomputed from PNG',
    display='reconstruction columns show the full prediction, without copying visible ground-truth patches',
    boundary='Different model progress and optimizer update budgets; qualitative comparison only', pairs={})

for pair in ['best', 'latest']:
    panel_data = []
    sources = []
    for item in data:
        event = item[pair]
        source = item['run'] / 'visualizations' / f"step_{event['step']:08d}.png"
        raw = source.read_bytes()
        (OUT / f"{pair}_{item['key']}_source.png").write_bytes(raw)
        array = np.array(Image.open(BytesIO(raw)).convert('RGB'))
        height, width = item['config']['model']['image_size']
        count = item['config']['vis_samples']
        columns = 3 if item['key'] == 'baseline_b32' else 4
        assert count >= 4 and array.shape == (height * count, width * columns, 3)
        # [sample, column, H, W, RGB], retaining every source display pixel.
        tiles = array.reshape(count, height, columns, width, 3).transpose(0, 2, 1, 3, 4)
        panel_data.append(tiles[:4])
        sources.append(dict(key=item['key'], source=str(source),
            sha256=hashlib.sha256(raw).hexdigest(), event=event,
            epoch_fraction=event['step'] / item['config']['steps_per_epoch']))
    for tiles in panel_data[1:]:
        assert np.array_equal(tiles[:, 0], panel_data[0][:, 0]), 'Original images differ'
        assert np.array_equal(tiles[:, 1], panel_data[0][:, 1]), 'Masked inputs differ'
    # The source uses midgray (128/255 after rounding) for masked pixels.
    masked = panel_data[0][:, 1]
    hidden = np.all(masked == 128, axis=-1)
    assert np.all(hidden.sum((1, 2)) == 429 * 64), 'Unexpected number of masked pixels'

    fig, axes = plt.subplots(4, 5, figsize=(12.7, 12.6))
    fig.subplots_adjust(left=.078, right=.985, top=.845, bottom=.08, hspace=.075, wspace=.06)
    descriptor = '各实验当前最佳验证点' if pair == 'best' else '各实验最新验证点'
    fig.suptitle(f'重建效果对照 · {descriptor}', x=.078, y=.978, ha='left', fontsize=20, color='#203449')
    fig.text(.078, .944, f'整理时间：{created:%Y年%m月%d日 %H:%M}（北京时间）  |  同图、同遮挡；固定前4张验证图',
             fontsize=10.5, color='#526477')
    titles = ['原图', '遮挡输入\n75% patch 被遮挡']
    for item, source in zip(data, sources):
        event = item[pair]
        titles.append(f"{item['label']}\n第 {source['epoch_fraction']:.2f} 轮\n验证 MSE {event['full_image_mse']:.6f}")
    for row in range(4):
        images = [panel_data[0][row, 0], panel_data[0][row, 1]] + [tiles[row, 2] for tiles in panel_data]
        for column, img in enumerate(images):
            ax = axes[row, column]
            ax.imshow(img, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(titles[column], fontsize=10.2, pad=10, color='#203449')
        axes[row, 0].set_ylabel(data[0]['names'][row], rotation=90, fontsize=9, labelpad=10, color='#526477')
    fig.text(.078, .047, '列标题的 MSE 是256张验证图的平均值；重建图完整来自模型输出，没有用原图补回可见区域。',
             fontsize=9, color='#526477')
    fig.text(.078, .023, '三者训练进度不同；此图用于查看当前效果。输入与遮挡列已经逐像素核对一致。',
             fontsize=9, color='#526477')
    for extension in ['png', 'pdf']:
        fig.savefig(OUT / f'{pair}_reconstruction_comparison.{extension}', dpi=155)
    plt.close(fig)
    report['pairs'][pair] = dict(sources=sources, same_originals=True, same_masked_inputs=True,
        masked_pixels_per_image=hidden.sum((1, 2)).tolist())

report['pairs_same_originals'] = True
(OUT / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
print(json.dumps(dict(outdir=str(OUT), filenames=report['filenames'],
    best=[dict(key=s['key'], step=s['event']['step'], mse=s['event']['full_image_mse'])
          for s in report['pairs']['best']['sources']],
    latest=[dict(key=s['key'], step=s['event']['step'], mse=s['event']['full_image_mse'])
            for s in report['pairs']['latest']['sources']]), ensure_ascii=False, indent=2))
