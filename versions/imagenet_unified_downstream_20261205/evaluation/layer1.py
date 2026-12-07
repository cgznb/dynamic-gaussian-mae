"""Full-val reconstruction and paired camera interventions."""
from __future__ import annotations
import fcntl
import json
import math
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Subset
from .common import Stage, fingerprint, sha256_file, write_json
from .estimators import InceptionPool3, RunningCov, batch_ssim, make_ssim_window, frechet_distance


def loader_for(dataset, args, batch_size=None):
    return DataLoader(dataset, batch_size=batch_size or args.batch_size, shuffle=False,
                      num_workers=args.workers, pin_memory=True, persistent_workers=False)


def finite_summary(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"valid_n": 0, "mean": None, "std": None, "min": None, "p05": None, "p95": None, "max": None}
    return {"valid_n": len(x), "mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
            "p05": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.std() <= 1e-8 or y.std() <= 1e-8:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def gt_statistics(adapter, dataset, args, data_identity, inception):
    weight = Path(torch.hub.get_dir()) / 'checkpoints/inception_v3_google-0cc3c7bd.pth'
    contract = {"data": data_identity, "count": len(dataset), "transform": "Resize256BicubicAA_CenterCrop224_RGB01",
                "inception": "torchvision_IMAGENET1K_V1_transform_input_true_fcIdentity_bf16_299bilinear_explicit_imagenet_norm",
                "weight_sha256": sha256_file(weight), "torch": torch.__version__}
    key = fingerprint(contract)
    root = Path(args.output_root) / '_shared' / ('gt_inception_' + key)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'cache.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stats_path, receipt = root / 'stats.npz', root / 'completion.json'
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved['contract'] != contract or saved['sha256'] != sha256_file(stats_path):
                raise ValueError('Ground-truth Inception cache identity mismatch')
            z = np.load(stats_path)
            return z['mu'], z['cov'], contract
        covariance = RunningCov(2048)
        for images, _, _ in loader_for(dataset, args):
            feats = inception(images.to(adapter.device, non_blocking=True)).cpu().numpy()
            covariance.update(feats)
        if covariance.n != len(dataset):
            raise ValueError('Ground-truth Inception count mismatch')
        mu, cov = covariance.stats()
        np.savez(stats_path, mu=mu, cov=cov)
        write_json(receipt, {"contract": contract, "sha256": sha256_file(stats_path)})
        return mu, cov, contract


@torch.no_grad()
def reconstruction(adapter, dataset, args, identity, data_identity, output):
    protocol = {"dataset": data_identity, "samples": 50000, "mask": 0.0, "image_size": 224,
                "prediction_clamp": [0, 1], "amp": "bf16", "camera": "native", "geometry": "per_image_equal_weight_and_active_gaussian_pooled",
                "rfid": "historical_torchvision_InceptionPool3", "batch_size": args.batch_size}
    stage = Stage(output, 'reconstruction', identity, protocol)
    if stage.done():
        return stage.summary()
    if len(dataset) != 50000:
        raise ValueError('Reconstruction requires the complete val50K')
    started = time.monotonic()
    inception = InceptionPool3(adapter.device)
    gt_mu, gt_cov, gt_contract = gt_statistics(adapter, dataset, args, data_identity, inception)
    covariance = RunningCov(2048)
    window = make_ssim_window(device=adapter.device)
    all_metrics, all_cameras, all_geometry = [], [], []
    pooled = np.zeros(7, dtype=np.float64)  # K, sum_z, sum_z2, sum_scale, opacity, absxy, images_nonempty
    previews = []
    seen = 0
    for batch_no, (images, labels, indices) in enumerate(loader_for(dataset, args)):
        if not torch.equal(indices, torch.arange(seen, seen + len(images))):
            raise ValueError('Validation order/coverage changed')
        images = images.to(adapter.device, non_blocking=True)
        state = adapter.decode(images, 0.0)
        pred = adapter.render(state).clamp(0, 1)
        mse = (pred - images).square().mean((1, 2, 3))
        psnr = -10 * torch.log10(mse.clamp_min(1e-12))
        ssim = batch_ssim(pred, images, window)
        covariance.update(inception(pred).cpu().numpy())
        all_metrics.append(torch.stack((indices.to(adapter.device), labels.to(adapter.device), mse, psnr, ssim), 1).cpu().numpy())
        all_cameras.append(state['cameras'].cpu().numpy())
        for gaussians in state['gaussians']:
            means, _, scales, opacity, _ = gaussians
            k = len(means)
            if k:
                z = means[:, 2].double()
                row = [k, z.mean().item(), z.std(unbiased=False).item(), scales.double().mean().item(), opacity.double().mean().item(), means[:, :2].double().abs().mean().item()]
                pooled += [k, z.sum().item(), z.square().sum().item(), scales.double().sum().item(), opacity.double().sum().item(), means[:, :2].double().abs().sum().item(), 1]
            else:
                row = [0, np.nan, np.nan, np.nan, np.nan, np.nan]
            all_geometry.append(row)
        if len(previews) < 8:
            for i in range(min(8 - len(previews), len(images))):
                pair = torch.cat((images[i], pred[i]), 2).permute(1, 2, 0).cpu().numpy()
                previews.append(np.uint8(np.clip(pair * 255, 0, 255)))
        seen += len(images)
        if batch_no % 100 == 0 or seen == len(dataset):
            print(f'[reconstruction] {seen}/{len(dataset)}', flush=True)
    metrics, cameras, geometry = np.concatenate(all_metrics), np.concatenate(all_cameras), np.asarray(all_geometry)
    if seen != 50000 or covariance.n != 50000:
        raise ValueError('Full validation coverage failed')
    mu, cov = covariance.stats()
    np.savez(stage.root / 'per_image.npz', metric_columns=np.array(['sample_index','label','mse','psnr','ssim']), metrics=metrics,
             cameras=cameras, geometry_columns=np.array(['K','z_mean','z_std_population','scale_mean','opacity_mean','abs_xy_mean']), geometry=geometry)
    np.savez(stage.root / 'pred_inception_stats.npz', mu=mu, cov=cov)
    Image.fromarray(np.concatenate(previews, 0)).save(stage.root / 'reconstruction_preview.png')
    mean_mse = float(metrics[:, 2].astype(np.float64).mean())
    total_k = pooled[0]
    pooled_summary = {"active_gaussians": int(total_k), "nonempty_images": int(pooled[6])}
    if total_k:
        pooled_summary.update(z_mean=float(pooled[1]/total_k), z_std=float(math.sqrt(max(0, pooled[2]/total_k-(pooled[1]/total_k)**2))),
                              scale_mean=float(pooled[3]/(3*total_k)), opacity_mean=float(pooled[4]/total_k), abs_xy_mean=float(pooled[5]/(2*total_k)))
    summary = {"samples": seen, "model": adapter.meta, "mean_mse": mean_mse,
               "mean_per_image_psnr": float(metrics[:,3].astype(np.float64).mean()),
               "global_psnr_from_mean_mse": -10*math.log10(max(mean_mse,1e-12)), "mean_ssim": float(metrics[:,4].astype(np.float64).mean()),
               "rFID": frechet_distance(gt_mu, gt_cov, mu, cov), "inception_contract": gt_contract,
               "camera_mask0": {name: finite_summary(cameras[:, i]) for i,name in enumerate(['focal','shift_x','shift_y'])},
               "gaussian_per_image": {name: finite_summary(geometry[:,i]) for i,name in enumerate(['K','z_mean','z_std_population','scale_mean','opacity_mean','abs_xy_mean'])},
               "gaussian_pooled": pooled_summary, "elapsed_sec": time.monotonic()-started}
    return stage.finish(summary, ['per_image.npz','pred_inception_stats.npz','reconstruction_preview.png'])


@torch.no_grad()
def camera_interventions(adapter, dataset, args, identity, data_identity, output):
    protocol = {"dataset": data_identity, "samples":4096, "subset":"round(i*(N-1)/4095), i=0..4095; historical evenly-spaced indices",
                "masks":[0.0,0.75], "mask_seed":1044, "batch_size":args.batch_size,
                "conditions":["native","arithmetic_mean_actual_camera","configured_base_camera"],
                "pairing":"same decoded Gaussians for all three renders", "camera_mean":"estimated separately per mask on same subset"}
    stage = Stage(output,'camera',identity,protocol)
    if stage.done():
        return stage.summary()
    if adapter.entry['variant'] == 'fixed':
        return stage.finish({"status":"not_applicable", "applicable":False, "reason":"Fixed model has no predicted camera to replace", "model":adapter.meta})
    subset_indices = [round(i*(len(dataset)-1)/4095) for i in range(4096)]
    if len(set(subset_indices)) != 4096:
        raise ValueError('Camera subset duplicates')
    subset = Subset(dataset,subset_indices)
    results, artifacts = {}, []
    for ratio in (0.0,0.75):
        camera_rows = []
        for images, _, indices in loader_for(subset,args):
            images = images.to(adapter.device,non_blocking=True)
            perm = adapter.data.deterministic_patch_perm(1044,indices,adapter.model.num_patches).to(adapter.device) if ratio else None
            state = adapter.decode(images,ratio,perm)
            camera_rows.append(state['cameras'].cpu().numpy())
        native_cameras = np.concatenate(camera_rows)
        mean_camera = torch.from_numpy(native_cameras.mean(0)).to(adapter.device)
        base_camera = mean_camera.new_tensor([adapter.focal,0.,0.])
        rows = []
        offset = 0
        for images, labels, indices in loader_for(subset,args):
            images = images.to(adapter.device,non_blocking=True)
            perm = adapter.data.deterministic_patch_perm(1044,indices,adapter.model.num_patches).to(adapter.device) if ratio else None
            state = adapter.decode(images,ratio,perm)
            if not np.allclose(state['cameras'].cpu().numpy(),native_cameras[offset:offset+len(images)],rtol=0,atol=1e-6):
                raise ValueError('Camera decoding is not deterministic across mean/paired passes')
            errors = []
            for camera in (None,mean_camera,base_camera):
                full,masked = adapter.patch_errors(adapter.render(state,camera),state)
                errors.extend((full,masked))
            gray = .2126*images[:,0]+.7152*images[:,1]+.0722*images[:,2]
            gradient = (gray[:,:,1:]-gray[:,:,:-1]).abs().mean((1,2))+(gray[:,1:]-gray[:,:-1]).abs().mean((1,2))
            rows.append(torch.stack((indices.to(adapter.device),labels.to(adapter.device),*errors,gray.mean((1,2)),gradient),1).cpu().numpy())
            offset += len(images)
        data = np.concatenate(rows)
        if offset != 4096:
            raise ValueError('Camera sample count mismatch')
        filename = f'mask{int(ratio*100)}_per_image.npz'
        np.savez(stage.root/filename, data=data, cameras=native_cameras,
                 columns=np.array(['sample_index','label','native_full_mse','native_masked_mse','mean_full_mse','mean_masked_mse','base_full_mse','base_masked_mse','luminance','gradient']))
        artifacts.append(filename)
        conditions = {name:{'full_mse':float(data[:,2+2*i].astype(np.float64).mean()),'masked_mse':float(data[:,3+2*i].astype(np.float64).mean())} for i,name in enumerate(['native','locked_global_mean_camera','locked_configured_base_camera'])}
        results[str(ratio)] = {"samples":4096, **conditions, "mean_camera":mean_camera.cpu().tolist(),"base_camera":base_camera.cpu().tolist(),
                               "focal_std":float(native_cameras[:,0].std()),"focal_corr_luminance":correlation(native_cameras[:,0],data[:,8]),
                               "focal_corr_edge_energy":correlation(native_cameras[:,0],data[:,9])}
    return stage.finish({"model":adapter.meta,"results":results,"undefined_correlations":None},artifacts)
