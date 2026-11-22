"""Freeze the two official log prefixes and compare the half-LR branch origins."""
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '20261119_all14_training_curves'))
import base_exporter as base
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

cut = datetime.now(timezone.utc)
root = base.BASE.parent / 'reports' / ('fixed512_halflr_curves_' + cut.strftime('%Y%m%dT%H%M%SZ'))
root.mkdir()
specs = [('4x8', 'spatial_fixed_count_b_2gpu_20261115', '#006b70'),
         ('32x1', 'spatial_legacy_b_fixed_batch32_20261118', '#92491b')]
runs = [base.capture(dict(id=name, relative=f'{path}/b_fixed512/joint_s12'), cut, root)
        for name, path, color in specs]
assert runs[0]['manifest']['val_names_sha256'] == runs[1]['manifest']['val_names_sha256']
def panel(ax, run, detail, color):
    tx, vx = run['tx'], run['vx']
    ty = base.values(run['train'], 'train_mse'); vy = base.values(run['val'], 'full_image_mse')
    best = int(np.argmin(vy)); lo = tx[-1] - 20 if detail else 0
    ax.plot(tx, ty, c='#b5bfc7', lw=.45, alpha=.60, label='Train (logged)', rasterized=True)
    ax.plot(tx, base.trailing(ty, 51), c='#364b66', lw=.9, label='Train (51-point mean)')
    ax.plot(vx, vy, '.-', c=color, lw=.65, ms=2.7, label='Validation (raw)')
    ax.scatter(vx[best], vy[best], c='#b93343', edgecolors='white', linewidth=.8, marker='D', s=55,
               zorder=5, label='Selected checkpoint')
    ax.set_xlim(lo, tx[-1]+.5)
    if detail:
        y = np.r_[ty[tx>=lo], vy[vx>=lo]]
        ax.set_ylim(y.min()-.00012, y.max()+.00012)
    else: ax.set_yscale('log')
    ax.set(xlabel='Cumulative epoch', ylabel='Full-image RGB MSE')
    ax.grid(alpha=.18); ax.spines[['top','right']].set_visible(False)
    ax.set_title(('Last 20 epochs' if detail else 'Full training (log scale)') + '   |   ' + run['spec']['id'], loc='left')

with PdfPages(root/'fixed512_curves.pdf') as pdf:
    for name, indices in [('overview', [0,1]), ('batch4', [0]), ('batch32', [1])]:
        fig, axes = plt.subplots(len(indices), 2, squeeze=False, figsize=(12,7.7 if len(indices)==2 else 4.8))
        fig.suptitle('Fixed 512 Gaussians  |  S1 + S2 joint training, parent LR = 0.0001', x=.08, ha='left', fontsize=16)
        for row,i in enumerate(indices):
            for col in (0,1): panel(axes[row,col], runs[i], col, specs[i][2])
        h, l = axes[0,0].get_legend_handles_labels(); fig.legend(h,l,ncol=4,loc='lower center',frameon=False)
        fig.tight_layout(rect=(0,.07,1,.95)); pdf.savefig(fig); fig.savefig(root/(name+'.png'),dpi=155); plt.close(fig)
base.write_json(root/'summary.json', dict(cutoff=cut.isoformat(), runs=[r['summary'] for r in runs]))
for r in runs:
    s=r['summary']; print(s['id'], s['status'], s['fractional_epochs'], s['selected_best_validation']['step'], s['selected_best_validation']['full_image_mse'], s['latest_validation']['full_image_mse'], s['early_stopping'])
print(root)
