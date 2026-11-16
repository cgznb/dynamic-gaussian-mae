"""Annotation alignment and geometry tests; no data downloads or CUDA needed."""
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import (CelebADataset, LANDMARK_NAMES, crop_box, cropped_landmarks,
                  load_metadata, task_targets)


class DataContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "img_align_celeba").mkdir()
        self.names = ["000001.jpg", "000002.jpg", "000003.jpg"]
        self.attrs = [[1 if (i + j) % 2 else -1 for j in range(40)] for i in range(3)]
        self.points = [10, 20, 50, 20, 30, 40, 20, 60, 40, 60]
        for i, name in enumerate(self.names):
            array = np.zeros((218, 178, 3), dtype=np.uint8)
            array[..., 0] = np.arange(178, dtype=np.uint8)
            array[..., 1] = np.arange(218, dtype=np.uint8)[:, None]
            Image.fromarray(array).save(self.root / "img_align_celeba" / name, format="PNG")
        (self.root / "list_eval_partition.txt").write_text("".join(f"{name} {i}\n" for i, name in enumerate(self.names)))
        self.write_attrs()
        (self.root / "list_landmarks_align_celeba.txt").write_text(
            "3\n" + " ".join(LANDMARK_NAMES) + "\n" +
            "".join(name + " " + " ".join(map(str, self.points)) + "\n" for name in self.names))

    def write_attrs(self, names=None, rows=None):
        names = self.names if names is None else names
        rows = self.attrs if rows is None else rows
        (self.root / "list_attr_celeba.txt").write_text(
            f"{len(names)}\n" + " ".join(f"Attr{i}" for i in range(40)) + "\n" +
            "".join(name + " " + " ".join(map(str, row)) + "\n" for name, row in zip(names, rows)))

    def test_labels_are_aligned_by_filename(self):
        self.write_attrs(self.names[::-1], self.attrs[::-1])
        metadata = load_metadata(self.root, strict=False)
        self.assertEqual(metadata["names"], self.names)
        np.testing.assert_array_equal(metadata["splits"], [0, 1, 2])
        np.testing.assert_array_equal(metadata["attributes"], (np.array(self.attrs) + 1) / 2)
        self.assertEqual(metadata["attributes"].dtype, np.float32)
        self.assertEqual(metadata["landmarks"].shape, (3, 5, 2))

    def test_image_and_landmark_crop_are_identical(self):
        metadata = load_metadata(self.root, strict=False)
        image, name = CelebADataset(self.root, self.names, metadata)[0]
        self.assertEqual(name, self.names[0])
        self.assertEqual(tuple(image.shape), (3, 208, 176))
        self.assertAlmostEqual(float(image[0, 0, 0]), 1 / 255, places=7)
        self.assertAlmostEqual(float(image[1, 0, 0]), 5 / 255, places=7)
        self.assertEqual(crop_box((178, 218)), (1, 5, 177, 213))
        target = task_targets(metadata, [name], "landmarks")
        self.assertEqual(target.shape, (1, 10))
        pixels = target.reshape(1, 5, 2) * [176, 208]
        np.testing.assert_allclose(pixels[0], np.array(self.points).reshape(5, 2) - [1, 5], atol=1e-5)
        self.assertAlmostEqual(float(np.linalg.norm(pixels[0, 0] - pixels[0, 1])), 40., places=5)
        self.assertEqual(cropped_landmarks(metadata).shape, (3, 5, 2))

    def test_missing_or_duplicate_annotations_rejected(self):
        self.write_attrs(self.names[:2], self.attrs[:2])
        with self.assertRaisesRegex(ValueError, "filename set mismatch"):
            load_metadata(self.root, strict=False)
        self.write_attrs([self.names[0], self.names[0], self.names[2]])
        with self.assertRaisesRegex(ValueError, "Duplicate annotation"):
            load_metadata(self.root, strict=False)

    def test_wrong_attribute_domain_rejected(self):
        self.attrs[0][3] = 0
        self.write_attrs()
        with self.assertRaisesRegex(ValueError, "must be -1 or"):
            load_metadata(self.root, strict=False)

    def test_missing_files_wrong_geometry_and_strict_hash_rejected(self):
        with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
            load_metadata(self.root)
        Image.new("RGB", (176, 208)).save(self.root / "img_align_celeba" / self.names[0])
        with self.assertRaisesRegex(ValueError, "geometry"):
            load_metadata(self.root, strict=False)
        (self.root / "list_attr_celeba.txt").unlink()
        with self.assertRaises(FileNotFoundError):
            load_metadata(self.root, strict=False)

    def test_duplicate_partition_and_landmark_column_order_rejected(self):
        partition = self.root / "list_eval_partition.txt"
        partition.write_text(partition.read_text() + "000001.jpg 1\n")
        with self.assertRaisesRegex(ValueError, "Duplicate partition"):
            load_metadata(self.root, strict=False)
        partition.write_text("".join(f"{name} {i}\n" for i, name in enumerate(self.names)))
        landmarks = self.root / "list_landmarks_align_celeba.txt"
        landmarks.write_text(landmarks.read_text().replace("lefteye_x", "wrong_x"))
        with self.assertRaisesRegex(ValueError, "column order"):
            load_metadata(self.root, strict=False)

    def test_unknown_target_names_and_tasks_rejected(self):
        metadata = load_metadata(self.root, strict=False)
        with self.assertRaisesRegex(ValueError, "absent"):
            task_targets(metadata, ["999999.jpg"], "attributes")
        with self.assertRaisesRegex(ValueError, "Unknown downstream"):
            task_targets(metadata, self.names, "identity")
        with self.assertRaisesRegex(ValueError, "Invalid CelebA filename"):
            CelebADataset(self.root, ["../000001.jpg"])


if __name__ == "__main__":
    unittest.main()
