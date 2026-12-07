"""CPU-only analysis of the frozen ImageNet camera-symbreak audit snapshot."""
from pathlib import Path
import csv
import hashlib
import json
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import fontManager

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / '20261205_all_imagenet_audit/raw_curves/imagenet1k_vitb_pe2_cam_symbreak_20261203'
RUNS = Path('/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_cam_symbreak_20261203')
SPECS = [('S13', 's13_dual_canon_soft', 80, 125, 92, 106, 116, (93, 115)),
         ('S1', 's1_dual_crop', 18, 43, 24, 26, 43, (25, 40))]
PARTS = [('train_masked_mse', 1., '自身重建'), ('train_xview_mse', .5, '交叉重建 ×0.5'),
         ('train_equiv_loss', .1, '等变 ×0.1'), ('train_anchor_loss', .001, '锚定 ×0.001'),
         ('train_canon_loss', 1., '规范（已加权）')]
COLORS = ['#2369ad', '#dc751c', '#29977c', '#8e67aa', '#a97556']
fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
plt.rcParams.update({'font.family': ['DejaVu Sans', 'Droid Sans Fallback'], 'font.size': 10,
                     'axes.unicode_minus': False, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 170})


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_run(spec):
    name, preset, *_ = spec
    p = BASE / preset / 'camera_head_seed44'
    config = json.loads((p / 'config.json').read_text())
    rows = []
    with (p / 'metrics.csv').open() as f:
        for r in csv.DictReader(f):
            d = {}
            for k, v in r.items():
                if v == '':
                    continue
                try:
                    d[k] = float(v)
                except ValueError:
                    d[k] = v
            rows.append(d)
    dedup = {(r['kind'], r['step']): r for r in rows}
    clean = sorted(dedup.values(), key=lambda r: r['step'])
    tr = [r for r in clean if r['kind'] == 'train']
    va = [r for r in clean if r['kind'] == 'val']
    groups = defaultdict(list)
    for r in tr:
        groups[int(r['epoch'])].append(r)
    vi = {int(r['epoch']): r for r in va}
    epochs = {}
    for e, rs in groups.items():
        d = {'epoch': e, 'train_logged_point_count': len(rs)}
        for k in rs[0]:
            if k.startswith('train_') or k == 'lr':
                d[k] = float(np.mean([r[k] for r in rs]))
        d.update({k: v for k, v in vi.get(e, {}).items() if k.startswith('val_')})
        epochs[e] = d
    errors = [abs(r['train_loss'] - sum(r[k] * w for k, w, _ in PARTS)) for r in tr if r['epoch'] > 10]
    assert max(errors) < 1e-7
    assert config['num_gaussians'] == 512
    assert all(r.get('train_cam_sup_loss', 0.) == 0 for r in tr)
    run = RUNS / preset / 'camera_head_seed44'
    source_checks = {k: sha(run / 'source' / k) == v for k, v in config['source_sha256'].items()}
    assert all(source_checks.values())
    cutoff = max(r['time'] for r in rows)
    lifecycle = []
    for line in (run / 'events.jsonl').read_text().splitlines():
        event = json.loads(line)
        if event.get('time', '') <= cutoff and event.get('event') not in ('train', 'validation'):
            lifecycle.append(event)
    return {'name': name, 'preset': preset, 'config': config, 'train': tr, 'val': va,
            'epochs': epochs, 'max_loss_reconstruction_error': max(errors),
            'duplicate_rows_removed_keep_last': len(rows) - len(clean), 'lifecycle': lifecycle,
            'source_checks': source_checks, 'snapshot_last_row_time': cutoff,
            'input_sha256': {str(p / fn): sha(p / fn) for fn in ('metrics.csv', 'config.json')}}


def rolling(y, n=11):
    return [float(np.mean(y[max(0, i-n+1):i+1])) for i in range(len(y))]


def plot_run(d, spec):
    name, _, lo, hi, ref, peak, recovered, span = spec
    tr = [r for r in d['train'] if lo-1 <= r['epoch'] <= hi]
    va = [r for r in d['val'] if lo <= r['epoch'] <= hi]
    ep = [r for e, r in sorted(d['epochs'].items()) if lo <= e <= hi and 'val_masked_mse' in r]
    x = [r['step'] / d['config']['steps_per_epoch'] for r in tr]
    vx = [r['epoch'] for r in va]
    ex = [r['epoch'] for r in ep]
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.3))
    fig.suptitle(f'{name} / Camera Head：重建反弹阶段，总训练目标整体改善', fontsize=16, y=.975)
    a = axs[0, 0]
    y = [r['train_masked_mse'] for r in tr]
    a.plot(x, y, color='#8db7db', alpha=.48, lw=.7, label='训练自身 MSE：原始日志点')
    a.plot(x, rolling(y), color=COLORS[0], lw=1.6, label='训练：11 个日志点滑动均值')
    a.plot(vx, [r['val_masked_mse'] for r in va], 'o-', color='#c34351', ms=3, lw=1.3, label='验证 MSE：逐轮原值')
    a.set_title('① 自身重建：训练与验证均出现反弹')
    a.set_ylabel('Masked RGB MSE')
    a.legend(fontsize=8, loc='best')
    a = axs[0, 1]
    base = d['epochs'][ref]
    for (key, weight, label), color in zip(PARTS, COLORS):
        if key == 'train_canon_loss' and name == 'S1':
            continue
        a.plot(ex, [(r[key]-base[key])*weight for r in ep], label=label, color=color, lw=1.4)
    a.plot(ex, [r['train_loss']-base['train_loss'] for r in ep], '--', color='#242b35', lw=2, label='总目标变化')
    a.axhline(0, color='#777777', lw=.7)
    a.set_title(f'② 各加权项相对第 {ref} 轮的变化')
    a.set_ylabel('每轮日志点均值之差；负数为改善')
    a.legend(fontsize=8, ncol=2, loc='lower left')
    a = axs[1, 0]
    f = np.array([r['val_focal_mean'] for r in va])
    sd = np.array([r['val_focal_std'] for r in va])
    a.fill_between(vx, f-sd, f+sd, color='#cca65f', alpha=.22, label='验证图像间 ±1 SD')
    a.plot(vx, f, 'o-', color='#a66b15', ms=3, label='平均焦距')
    a.set_title('③ 相机投影参数同时发生明显变化')
    a.set_ylabel('焦距（像素）')
    a.legend(fontsize=8, loc='best')
    a = axs[1, 1]
    a.plot(vx, [r['val_dual_xview_mse'] for r in va], 'o-', color='#4b8b75', ms=3, lw=1.4)
    a.set_title('④ 验证交叉重建：未同步出现训练端的大幅改善' if name == 'S13' else '④ 验证交叉重建：ep24→26 未改善，随后下降')
    a.set_ylabel('固定双裁剪、无光度增强的 RGB MSE')
    for a in axs.flat:
        a.set_xlim(lo, hi)
        a.axvspan(*span, color='#e7b95b', alpha=.10)
        a.axvline(ref, color='#777777', lw=.7, ls=':')
        a.axvline(peak, color='#b94444', lw=.8, ls=':')
        a.grid(alpha=.18)
        a.set_xlabel('Epoch')
    fig.text(.055, .036, '训练为随机双裁剪；主验证为固定 4096 图、CenterCrop、mask75。两者绝对值不直接比较。验证点均未平滑。', fontsize=9)
    fig.text(.055, .016, '分解图为每轮已记录 optimizer-step 的均值；非整轮全部样本均值。恢复后的重复 step 保留最后一次，原始 CSV 完整保留。', fontsize=9)
    fig.tight_layout(rect=(.02, .06, .99, .95))
    fig.savefig(OUT / f'{name.lower()}_diagnostic.png')
    return fig


def md_table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(str(v) for v in r)+' |' for r in rows])


def write_report(data):
    a, b = data
    s = a['epochs']
    t = b['epochs']
    lines = ['# v2 相机约束实验的波动诊断', '',
      '结论：最有依据的解释是多目标权衡，伴随相机投影参数与高斯表示重新适应。在这两段反弹的逐轮与窗口趋势中，主重建 MSE 上升，而优化器实际最小化的总损失整体下降；不代表每个原始 step 都如此。日志证明了损失收支与参数共变，但尚未证明某个模块或某项梯度是唯一触发原因。', '',
      '本报告使用 2026-12-05 全模型审计中生成的固定 CSV 快照，分析图中 S13 约 93–115 轮与 S1 约 24–40 轮的波动；不将其当作当前最新进度。只做 CPU 数据分析，没有加载权重、GPU 推理、训练或改动原运行。', '',
      '## 1. 优化的目标与图中指标不同', '',
      '第 10 轮后，S13 总损失 = 双视图自身 masked MSE + 0.5×交叉 RGB MSE + 0.1×裁剪等变损失 + 0.001×相机均值锚定损失 + 已加权软规范损失。S1 去掉软规范项；两者相机标签监督均为零。自身重建是 A/B 裁剪平均，交叉重建是把 A 的高斯用 B 的相机渲染并对照 B，反向同理。', '',
      f'已逐行复核第 10 轮后的总损失，S13 最大加和误差 {a["max_loss_reconstruction_error"]:.3g}，S1 {b["max_loss_reconstruction_error"]:.3g}。下表训练值为该轮日志点均值，每约 20 个 optimizer step 采样一次并记录轮末；不是整轮所有样本均值。', '',
      '## 2. 蓝色 S13：交叉重建收益抵消自身重建退步', '']
    fields = [('训练总损失','train_loss'), ('训练自身 MSE','train_masked_mse'),
              ('训练交叉 MSE（未加权）','train_xview_mse'), ('软规范（已加权）','train_canon_loss'),
              ('验证 masked MSE','val_masked_mse'), ('验证平均焦距','val_focal_mean')]
    lines += [md_table(['指标', 'ep92：反弹前', 'ep106：反弹高点', 'ep116：恢复后'],
                       [[label]+[f'{s[e][key]:.6f}' for e in (92,106,116)] for label,key in fields]), '',
      'ep92→106，总损失下降约 5.0%，训练交叉 MSE 下降约 18.2%；但训练自身 MSE 上升约 2.8%，验证 MSE 上升约 10.7%，平均焦距由 530 增到 778。实际的加权收支如下：', '',
      md_table(['损失项', 'ep106 − ep92'], [[label, f'{(s[106][key]-s[92][key])*w:+.9f}'] for key,w,label in PARTS] +
               [['总损失',f'{s[106]["train_loss"]-s[92]["train_loss"]:+.9f}']]), '',
      '因此不能说“为了满足软规范而牺牲重建”：软规范损失本身也上升。支付其他项代价的主要收益来自训练交叉重建。', '',
      '稳健窗口对照（每轮等权平均）：', '']
    windows = [(80,92),(93,108)]
    keys = [('训练总损失','train_loss'),('训练自身 MSE','train_masked_mse'),('训练交叉 MSE','train_xview_mse'),
            ('验证主 MSE','val_masked_mse'),('验证交叉 MSE','val_dual_xview_mse'),('平均焦距','val_focal_mean'),
            ('高斯平面半径','val_gauss_rxy_mean'),('高斯 scale','val_gauss_gscale_mean')]
    lines += [md_table(['指标','ep80–92','ep93–108'], [[label]+[f'{np.mean([s[e][key] for e in range(lo,hi+1)]):.8f}' for lo,hi in windows] for label,key in keys]), '',
      '验证交叉 MSE 维持在约 0.0398–0.0399，没有复现训练端的大幅收益，不能把训练改善称为几何泛化改善。ep116 主验证已优于 ep92，焦距却仍约 793：焦距增加本身并不等于重建必然变差，更符合投影与表示经过一段重新适应。S13 的半径并未与焦距严格反向变化，不能断言已证明某种精确尺度补偿。', '',
      '## 3. 橙色 S1：更早出现同类权衡，且有尺度补偿迹象', '',
      md_table(['指标','ep24','ep26','ep43'], [[label]+[f'{t[e][key]:.6f}' for e in (24,26,43)] for label,key in
        [('训练总损失','train_loss'),('训练自身 MSE','train_masked_mse'),('验证 MSE','val_masked_mse'),
         ('平均焦距','val_focal_mean'),('高斯平面半径','val_gauss_rxy_mean')]]), '',
      'ep24→26 验证 MSE 上升 35.2%，但训练交叉与等变两项改善抵消自身重建变差，总损失继续下降。焦距 499→767，高斯半径 1.77→1.20，符合放大焦距、缩小点云的共同调整。两者均值乘积仅变化约 4.3%，但均值乘积不是逐图投影尺寸，不能作为投影严格不变的证明。S1 没有规范项，不能归因为软规范失效。至快照 ep43，验证已恢复至 0.022224，优于峰前 ep24。', '',
      '## 4. 为什么这类设置更容易发生参数调整', '',
      '- 双裁剪交叉重建同时更新相机和高斯，实际没有 detach 高斯。优化器可以通过多条参数路径降低交叉项，同时暂时抬高主重建。',
      '- 裁剪等变项约束 log(fB)−log(fA) 与裁剪比例的关系；共同提高两边 log 焦距不改变这一残差。相机均值锚定权重仅 0.001，S13 的软规范允许支付有限代价偏离目标，S1 则没有规范项。',
      '- S3 硬规范、单视图设置既少了双视图目标，也减少了几何尺度自由度。它更平稳与上述机制相容，但同时改变了多项设置，不能仅凭这张图判定是硬规范一项带来的因果收益，也不能据此推断下游表征更好。', '',
      '## 5. 一个优先级较高的实现假设：两视图独立光度增强', '',
      '源码对两张 crop 分别调用 RandAug，因此亮度、颜色、Solarize 等光度变化可能不同。交叉 RGB 重建却拿 A 学到的颜色去匹配 B 的独立增强目标，这引入了并非相机几何导致的颜色差异。设计属性已经核实，是否触发本次具体峰值仍未知。训练交叉项改善但无增强验证交叉项近乎不变，也要求谨慎解读其收益。', '',
      '## 6. 排除项与证据边界', '',
      '- 四个 run 固定 512 个高斯，本次不是 Count-only 中高斯数量跳变。主验证是固定 4096 图、CenterCrop、固定 mask75；额外双视图验证采用确定性裁剪且不做光度 RandAug。',
      '- 交叉权重在 ep10 达到全值，LR warmup 于 ep20 结束并平滑余弦下降，软规范从开始全权重启用；ep93–106 或 ep26 没有新阶段切换。',
      '- S13 在完成 ep109 和 ep112 后发生 resume，反弹起点与 ep106 高点均早于首次恢复，因此不能用恢复解释起因；不排除恢复影响后续小幅波动。S1 没有 resume 或重复 step。',
      '- 已启用全模型梯度裁剪 1.0，相机 LR 已是主干的 0.1 倍。未记录各模块梯度范数/夹角/裁剪频率，无法断言梯度爆炸或证明梯度冲突。',
      '- 焦距有界，约 168.67–1859.27 像素；均值远离上界不等于所有样本都未饱和。没有尾部分位数和饱和率。camera_energy 是 crop A 的未限幅 raw 参数平方均值，不是物理焦距能量。', '',
      '## 7. 下一步按区分力排序', '',
      '1. 在新隔离对照中，共享两视图的光度增强，或用统一的未增强 RGB 重建目标；保持裁剪几何与其余设置不变，验证颜色目标不一致的影响。',
      '2. 在固定图像/裁剪/掩码上记录每项损失对 encoder、相机、高斯分支的梯度范数和方向，同时记录相机分位数、饱和率及高斯可见比例，判断哪条更新路径带来重建反弹。',
      '3. 单变量测试交叉损失权重或相机/几何更新速率，并同时看总损失、自身与交叉验证、相机干预效果及下游探针。不能只以曲线更平滑判定方法更好。', '',
      '本次只完成诊断，没有执行上述新实验。', '',
      '## 产物与复现', '',
      '- `symbreak_diagnostic.pdf`：两页诊断；`s13_diagnostic.png`、`s1_diagnostic.png`：独立图。',
      '- `evidence.json`：固定输入哈希、源码匹配、恢复事件、全部逐轮日志点均值、损失重构误差。',
      '- `epoch_summary.csv`：全部逐轮汇总；原始日志在上级全模型审计的 `raw_curves/` 中完整保留。',
      '- `s1_audit.md/json` 与 `source_audit.md`：细分审计。',
      '- 复现：`/root/miniconda3/bin/python paper/training_reports/20261205_symbreak_instability/analyze_symbreak.py`。', '']
    (OUT / 'REPORT_ZH.md').write_text('\n'.join(lines))


def main():
    data = [load_run(s) for s in SPECS]
    with PdfPages(OUT / 'symbreak_diagnostic.pdf') as pdf:
        for d, s in zip(data, SPECS):
            fig = plot_run(d, s)
            pdf.savefig(fig)
            plt.close(fig)
    evidence = [{k: v for k, v in d.items() if k not in ('train','val')} for d in data]
    (OUT / 'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n')
    rows = [{'run': d['name'], **e} for d in data for e in d['epochs'].values()]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / 'epoch_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    write_report(data)
    print(json.dumps({d['name']: {'last_snapshot_epoch': max(d['epochs']),
                                  'max_loss_error': d['max_loss_reconstruction_error'],
                                  'duplicate_rows_removed': d['duplicate_rows_removed_keep_last']}
                      for d in data}, indent=2))


if __name__ == '__main__':
    main()
