"""CPU regression tests for offline camera-cache provenance and crop geometry."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from training.imagenet_data import (CameraLabelCache, CameraSupervisedImageNetDataset,
    DualCropCameraSupervisedDataset, PairedDualCropTransform, TrackedPretrainTransform,
    TrackedEvalTransform, crop_camera_intrinsics)
from tools.camera_cache_io import (paths_sha256, merge_shards, read_cache, atomic_save_cache)
from tools.extract_imagenet_teacher_camera import (SyntheticMockAdapter,
    extract_index, HybridMergeTool)
from tools.extract_imagenet_exif_camera import focal_from_exif, extract_index as extract_exif_index


class CacheContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        rows = {}
        for split in ("train", "val"):
            rows[split] = []
            for i, size in enumerate(((100,120),(180,140),(127,213),(95,97))):
                path = f"{split}/{i}.png"
                (self.root/split).mkdir(exist_ok=True)
                # A nonconstant signal so mock extraction exercises real image data.
                yy, xx = np.indices((size[1],size[0]))
                rgb = np.stack((xx % 256,yy % 256,(xx+yy)%256),-1).astype(np.uint8)
                Image.fromarray(rgb).save(self.root/path)
                rows[split].append((path, i//2))
        self.index = dict(format_version=1,data_root=str(self.root),**rows)
        self.index["summary"] = {f"{s}_paths_sha256":paths_sha256(rows[s]) for s in rows}
        self.whole = self.root/"whole.npz"
        extract_index(self.index,self.whole,SyntheticMockAdapter(),provider="mock",batch_size=3)

    def tearDown(self):
        self.temp.cleanup()

    def test_training_clips_focal_targets_but_validation_keeps_physical_labels(self):
        from training.train_cam_symbreak_ddp import parse_args, make_datasets
        args = parse_args(["--variant", "camera_head", "--outdir", str(self.root/"run"),
            "--data-root", str(self.root), "--no-strict-imagenet1k",
            "--cam-sup-cache", str(self.whole), "--cam-sup-focal-ref", "1",
            "--camera-shift-mode", "principal_point", "--camera-max-log-focal-delta", "1.2",
            "--val-samples", "2", "--workers", "0"])
        train, val = make_datasets(args, self.index)
        self.assertAlmostEqual(train.dataset.max_log_focal_delta, 1.2)
        self.assertEqual(val.max_log_focal_delta, 0.0)
        self.assertLessEqual(float(train[0][1][0]), 1.2 + 1e-6)
        self.assertGreater(float(val[0][1][0]), 1.2)

    def test_cache_rejects_reordered_indices_and_invalid_schema(self):
        cache = CameraLabelCache(self.whole,self.index)
        self.assertGreater(cache.recommended_focal_ref,0)
        altered = copy.deepcopy(self.index)
        altered["val"][0],altered["val"][1] = altered["val"][1],altered["val"][0]
        with self.assertRaisesRegex(ValueError,"val_paths_sha256"):
            CameraLabelCache(self.whole,altered)
        arrays,metadata=read_cache(self.whole)
        arrays["train_conf"][0]=float("nan")
        corrupt=self.root/"corrupt.npz"
        atomic_save_cache(corrupt,arrays,metadata)
        with self.assertRaisesRegex(ValueError,"confidence"):
            CameraLabelCache(corrupt,self.index)
        arrays,metadata=read_cache(self.whole)
        arrays["train_orig_wh"][0]=0
        arrays["train_valid"][0]=0
        metadata["train_valid_count"]-=1
        atomic_save_cache(corrupt,arrays,metadata)
        with self.assertRaisesRegex(ValueError,"unreadable or unprocessed"):
            CameraLabelCache(corrupt,self.index)

    def test_shards_are_complete_disjoint_and_equal_to_unsharded(self):
        paths=[]
        for rank in range(3):
            path=self.root/f"shard{rank}.npz"; paths.append(path)
            extract_index(self.index,path,SyntheticMockAdapter(),provider="mock",shard_rank=rank,num_shards=3)
            with self.assertRaisesRegex(ValueError,"merged camera cache"):
                CameraLabelCache(path,self.index)
        with self.assertRaisesRegex(ValueError,"Missing|Incomplete"):
            merge_shards(paths[:2],self.index,self.root/"incomplete.npz")
        with self.assertRaisesRegex(ValueError,"overlap"):
            merge_shards([paths[0],paths[0],paths[2]],self.index,self.root/"duplicate.npz")
        merged=self.root/"merged.npz"
        merge_shards(paths,self.index,merged)
        whole=CameraLabelCache(self.whole,self.index)
        result=CameraLabelCache(merged,self.index)
        for key in whole.arrays:
            np.testing.assert_array_equal(whole.arrays[key],result.arrays[key])
        arrays,metadata=read_cache(paths[0])
        altered=copy.deepcopy(metadata)
        altered["provenance"]["weights"]="different-checkpoint"
        wrong=self.root/"wrong_weights.npz"
        atomic_save_cache(wrong,arrays,altered)
        with self.assertRaisesRegex(ValueError,"provenance"):
            merge_shards([wrong,*paths[1:]],self.index,self.root/"bad_provenance.npz")
        altered.pop("provenance")
        atomic_save_cache(wrong,arrays,altered)
        with self.assertRaisesRegex(ValueError,"provenance"):
            merge_shards([wrong,*paths[1:]],self.index,self.root/"missing_provenance.npz")
        # All legacy inputs remain compatible; mixing only some is forbidden.
        legacy=[]
        for i,path in enumerate(paths):
            a,m=read_cache(path);m.pop("provenance")
            lp=self.root/f"legacy{i}.npz";legacy.append(lp)
            atomic_save_cache(lp,a,m)
        merge_shards(legacy,self.index,self.root/"legacy_merged.npz")
        # GPU placement is recorded but does not change label semantics.
        metadata["extraction_device"]="cuda:7"
        atomic_save_cache(wrong,arrays,metadata)
        merge_shards([wrong,*paths[1:]],self.index,self.root/"mixed_device.npz")

    def test_hybrid_prefers_35mm_and_only_falls_back_for_teacher_missing(self):
        teacher,tm=read_cache(self.whole)
        exif={k:v.copy() for k,v in teacher.items()}
        em=dict(tm,provider="exif")
        for split in ("train","val"):
            exif[f"{split}_focal_px"][:]=np.array([130,140,150,160],np.float32)
            exif[f"{split}_conf"][:]=np.array([1,.8,.5,.8],np.float32)
            teacher[f"{split}_valid"][2]=0
            teacher[f"{split}_focal_px"][2]=np.nan
            teacher[f"{split}_conf"][2]=0
            tm[f"{split}_valid_count"]=3
        ep,tp,out=self.root/"exif.npz",self.root/"teacher.npz",self.root/"hybrid.npz"
        atomic_save_cache(ep,exif,em); atomic_save_cache(tp,teacher,tm)
        HybridMergeTool.merge(ep,tp,self.index,out)
        result=CameraLabelCache(out,self.index)
        self.assertEqual(result.get_train(0)["focal_px"],130)
        self.assertEqual(result.get_train(1)["focal_px"],float(teacher["train_focal_px"][1]))
        self.assertEqual(result.get_train(2)["focal_px"],150)
        self.assertEqual(result.get_train(3)["focal_px"],float(teacher["train_focal_px"][3]))

    def test_subset_cache_lookup_uses_original_index_and_checks_dimensions(self):
        cache=CameraLabelCache(self.whole,self.index)
        ds=CameraSupervisedImageNetDataset(self.root,[self.index["val"][3]],TrackedEvalTransform(),
                                           cache,split="val",index_map=[3])
        image,target,valid,conf,label,index=ds[0]
        self.assertEqual(index,0)
        self.assertEqual(label,1)
        self.assertEqual(tuple(image.shape),(3,224,224))
        self.assertTrue(torch.isfinite(target).all())
        bad=CameraSupervisedImageNetDataset(self.root,[self.index["val"][3]],TrackedEvalTransform(),
                                            cache,split="val",index_map=[0])
        with self.assertRaisesRegex(ValueError,"dimensions mismatch"):
            bad[0]

    def test_tracked_crop_projects_original_rays_and_dual_equivariance(self):
        width,height,focal=640,480,430.0
        crop=(70,110,200,200); size=224
        # Predict two ray projections, transform the original pixels explicitly,
        # and compare the camera implied by the tracked crop.
        values=crop_camera_intrinsics((width,height),crop,size,focal,True,.8,True)
        f,px,py,_,_=values
        rays=np.array([[-.2,.1],[.3,-.25]])
        original=focal*rays+np.array([width/2,height/2])
        cropped=(original-np.array([crop[1],crop[0]]))*size/crop[2]
        cropped[:,0]=size-cropped[:,0]
        flipped_rays=rays.copy();flipped_rays[:,0]*=-1
        predicted=f*flipped_rays+(size/2)*np.array([1+px,1+py])
        np.testing.assert_allclose(predicted,cropped,atol=1e-10)
        a,b=(30,100,320,320),(100,170,180,180)
        meta=PairedDualCropTransform.geometry(a,b,size)
        ca=crop_camera_intrinsics((width,height),a,size,focal)
        cb=crop_camera_intrinsics((width,height),b,size,focal)
        alpha=float(meta["alpha_a2b"])
        self.assertAlmostEqual(cb[0]/ca[0],alpha,places=6)
        self.assertAlmostEqual(cb[1]-alpha*ca[1],float(meta["beta_x_a2b"]),places=6)
        self.assertAlmostEqual(cb[2]-alpha*ca[2],float(meta["beta_y_a2b"]),places=6)
        cache=CameraLabelCache(self.whole,self.index)
        ds=DualCropCameraSupervisedDataset(self.root,self.index["train"],
                PairedDualCropTransform(randaug_mode="none"),cache,deterministic_seed=19)
        x=ds[0];y=ds[0]
        self.assertTrue(torch.equal(x[0],y[0]))
        self.assertTrue(torch.equal(x[3],y[3]))

    def test_exif_units_and_focal35_priority(self):
        for unit,mm in ((2,25.4),(3,10.0),(4,1.0),(5,.001)):
            # A 36 mm sensor recorded as 6000 native pixels then resized to 600.
            tags={37386:50,40962:6000,41486:6000*mm/36,41488:unit}
            focal,confidence,method=focal_from_exif(tags,600,400)
            self.assertAlmostEqual(focal,600*50/36,places=7)
            self.assertEqual((confidence,method),(.8,"focal_plane"))
            tags[41989]=35
            focal,confidence,method=focal_from_exif(tags,600,400)
            self.assertAlmostEqual(focal,600*35/36,places=7)
            self.assertEqual((confidence,method),(1.0,"focal35mm"))
        left,right=self.root/"exif_left.npz",self.root/"exif_right.npz"
        extract_exif_index(self.index,left,workers=0,shard_rank=0,num_shards=2)
        extract_exif_index(self.index,right,workers=0,shard_rank=1,num_shards=2,
                           sensor_db={"fixture manufacturer fixture camera":24.0})
        with self.assertRaisesRegex(ValueError,"provenance"):
            merge_shards([left,right],self.index,self.root/"mixed_sensor_db.npz")


if __name__ == "__main__":
    unittest.main(verbosity=2)
