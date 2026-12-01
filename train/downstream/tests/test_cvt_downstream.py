"""Named-field joins, downstream sample semantics and legacy parity."""
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from mmap_ninja import RaggedMmap
from torch.utils.data import DataLoader

from fm4npp.datasets.cvt_downstream import CVTDownstreamSource, downstream_split
from fm4npp.datasets.dataset import (
    TPCBatchDataset, EventSegmentTPCBatchDataset, MyCollator, get_data_loader, get_val_loader,
)
from fm4npp.datasets.dataset_pretrain import get_data_loader as get_pretraining_loaders
from train.pretrain.tests.test_cvt_hdf5 import loaders_params, publish_fixture


def event(ordinal=0, clones=False):
    # Segment labels, particle IDs, native track IDs and rows intentionally differ.
    n = 8
    c = {
        "xyz": np.column_stack((np.arange(n) + 7., np.zeros(n), np.arange(n))).astype("f4"),
        "primary_segment": np.array([3, 3, 3, -1, 8, 8, -1, -1]),
        "primary_tid": np.array([42, 42, 42, -1, 7, 7, -1, -1]),
        "ownership": np.array([1, 1, 1, 0, 1, 1, 2, 3]),
        "reco_segment": np.array([9, 9, 9, 9, 2, 2, -1, -1]),
        "native_track_id": np.array([25, 25, 25, 25, 11, 11, -1, -1]),
        "primary_pid": np.array([211, 211, 211, 0, -211, -211, 0, 0]),
        "primary_pid_valid": np.array([1, 1, 1, 0, 1, 1, 0, 0], dtype=bool),
        "endpoints": np.arange(n * 6).reshape(n, 6).astype("f4"),
        "direction": np.ones((n, 3), dtype="f4"), "length": np.ones(n), "pitch": np.ones(n),
    }
    c.update({k: np.arange(n) for k in ("detector", "layer", "sector", "cluster_id", "seed_strip")})
    p = {"tid": np.array([7, 42]), "observed_momentum": np.array([[.2, .3, .4], [1., 2., 3.]]),
         "observed_valid": np.ones((2, 3), dtype=bool), "vertex": np.zeros((2, 3)),
         "generated_energy": np.array([.6, 4.])}
    r = {"native": np.array([(11,), (25,)], dtype=[("ID", "i4")]),
         "purity_tid": np.array([42 if clones else 7, 42]),
         "purity_valid": np.ones(2, dtype=bool), "unique_owner": np.ones(2, dtype=bool),
         "purity": np.array([1., .75]), "benchmark_p": np.array([.54, 3.74]),
         "benchmark_theta": np.array([.7, .65]), "entrance_phi": np.array([.8, 1.1])}
    result = {"events/source_id": 17, "events/original_ordinal": ordinal}
    for domain, fields in (("clusters", c), ("particles", p), ("reco/cvt_tracks", r)):
        result.update({domain + "/" + k: v for k, v in fields.items()})
    return result


def dataset(root, cls=TPCBatchDataset, **kwargs):
    return cls(root, split="train", reader_type="hdf5", normalize=False,
               voxelize=False, return_dict=True, compute_neighbors=False,
               return_coatjava_seg_pred=True, **kwargs)


class DownstreamHDF5Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        publish_fixture(self.root, {s: [[event(i)]] for i, s in enumerate(("train", "validation", "test"))})

    def tearDown(self):
        self.tmp.cleanup()

    def test_theta_tokens_match_between_pretraining_and_downstream_loaders(self):
        pretraining = loaders_params(self.root)
        pretraining.coord_system = "theta"
        train, _, validation, _ = get_pretraining_loaders(pretraining, False)

        params = SimpleNamespace(**pretraining.params)
        params.coord_system = "theta"
        params.data_root = params.data_root_test = self.root
        params.local_batch_size = params.local_valid_batch_size = 1
        params.num_data_workers = 0
        params.adapter_sample_mode = "event"
        params.return_dict = True
        downstream_train, _, downstream_validation, _ = get_data_loader(params, False)
        points, labels, _ = train.dataset[0]
        for actual in (validation.dataset[0][0], downstream_train.dataset[0]["points"],
                       downstream_validation.dataset[0]["points"], get_val_loader(params, False).dataset[0]["points"]):
            torch.testing.assert_close(actual, points, rtol=0, atol=0)

        # The fixture has unique radii. Compare in radius order independently of serialization.
        theta = np.degrees(np.arctan2(np.arange(8) + 7., np.arange(8)))
        expected = torch.tensor((theta - 32.8) / (167.0 - 32.8), dtype=points.dtype)
        torch.testing.assert_close(points[points[:, 2].argsort(), 0], expected)
        self.assertEqual(labels.shape, (8,))

        params.adapter_sample_mode = "event_segment"
        params.segment_min_clusters = 2
        segments = get_val_loader(params, False).dataset
        segment = segments[0]["points"]
        expected_segment = points[labels == segments.idxlist[0][1]]
        torch.testing.assert_close(segment, expected_segment, rtol=0, atol=0)

    def test_theta_requires_cartesian_cvt_source(self):
        for options in (dict(input_layout="etaphr"), dict(get_cart=True)):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "require xyz inputs"):
                TPCBatchDataset(self.root, coord_system="theta", **options)

    def test_explicit_joins_and_binary_policy(self):
        source = CVTDownstreamSource(self.root, "train")
        reg = source.point_field(0, "reg_target")
        np.testing.assert_array_equal(reg[0, :3], [1, 2, 3])
        np.testing.assert_allclose(reg[4, :3], [.2, .3, .4])
        self.assertTrue(np.isnan(reg[[3, 6, 7]]).all())
        np.testing.assert_array_equal(source.point_field(0, "noise_target"), [0, 0, 0, 1, 0, 0, 1, 1])
        self.assertEqual(pickle.loads(pickle.dumps(source)).identity(0), {"source_id": 17, "original_ordinal": 0})
        source.close()



    def test_v2_downstream_preserves_format_and_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            publish_fixture(root, {"train": [[event()]]}, cluster_format="cvt-clusters-h5-v2")
            legacy = dataset(self.root)
            current = dataset(root)
            self.assertEqual(legacy.hdf5_source.contract["format"], "cvt-clusters-h5-v1")
            self.assertEqual(current.hdf5_source.contract["format"], "cvt-clusters-h5-v2")
            actual, expected = current[0], legacy[0]
            for key in ("points", "target", "reg_target", "noise_target", "source_id", "original_ordinal"):
                torch.testing.assert_close(actual[key], expected[key], equal_nan=True)
            current.hdf5_source.close()
            legacy.hdf5_source.close()

    def test_invalid_owner_join_fails_instead_of_using_a_row_number(self):
        row = event()
        row["particles/tid"] = np.array([7, 99])
        with tempfile.TemporaryDirectory() as tmp:
            publish_fixture(Path(tmp), {"test": [[row]]})
            source = CVTDownstreamSource(tmp, "test")
            with self.assertRaisesRegex(ValueError, "absent from particles"):
                source.point_field(0, "reg_target")
            source.close()

    def test_full_event_and_segment_samples(self):
        full = dataset(self.root)
        item = full[0]
        self.assertEqual(len(item["noise_target"]), 8)
        self.assertEqual(int(item["noise_target"].sum()), 3)
        segments = dataset(self.root, EventSegmentTPCBatchDataset, segment_min_clusters=2)
        self.assertEqual(len(segments), 2)
        self.assertEqual(int(segments[0]["noise_target"].sum()), 0)
        for workers in (0, 2):
            batch = next(iter(DataLoader(full, batch_size=1, num_workers=workers, collate_fn=MyCollator())))
            self.assertEqual(batch["source_id"].tolist(), [17])
            self.assertEqual(batch["original_ordinal"].tolist(), [0])

    def test_retired_mmap_paths_fail_before_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mmap_canonical_loose_truthseg_event_v7_01_complete_20260930"
            for cls in (TPCBatchDataset, EventSegmentTPCBatchDataset):
                with self.subTest(dataset=cls.__name__), self.assertRaisesRegex(ValueError, r"v7\.01"):
                    cls(root)

    def test_same_center_tensor_contract_as_legacy(self):
        source = CVTDownstreamSource(self.root, "train")
        with tempfile.TemporaryDirectory() as tmp:
            for stem in source.fields:
                RaggedMmap.from_lists(Path(tmp) / f"{stem}_train", [source.point_field(0, stem)])
            options = dict(split="train", normalize=False, voxelize=False, return_dict=True,
                           return_coatjava_seg_pred=True,
                           compute_neighbors=False)
            legacy = TPCBatchDataset(tmp, **options)[0]
            hdf5 = TPCBatchDataset(self.root, reader_type="hdf5", **options)[0]
            for key, value in legacy.items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(value, hdf5[key], equal_nan=True)
        source.close()



    def test_hilbert_grids_preserve_singletons_and_hdf5_row_alignment(self):
        row = event()
        phi = np.array([1.2, .5, 2., -.7, -1.3, 2.6, -.1, -1.8])
        row['clusters/xyz'] = np.column_stack((6.5 * np.cos(phi), 6.5 * np.sin(phi),
                                               np.arange(8) / 5)).astype('f4')
        singleton = {key: value[:1] if key.startswith('clusters/') else value
                     for key, value in event(1).items()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            publish_fixture(root, {'train': [[row, singleton]]})
            samples = []
            for grid in ('legacy_v1', 'unit_v2'):
                loader = TPCBatchDataset(root, split='train', reader_type='hdf5',
                                        hilbert_angular_grid=grid, normalize=True,
                                        voxelize=False, return_dict=True, compute_neighbors=False,
                                        return_coatjava_seg_pred=True)
                single = loader[1]
                self.assertEqual(single['points'].shape, (1, 3))
                self.assertEqual(single['target'].shape, (1,))
                self.assertEqual(single['noise_target'].tolist(), [0])
                samples.append(loader[0])
            old, new = samples
            old_eta, new_eta = old['points'][:, 0], new['points'][:, 0]
            self.assertFalse(torch.equal(old_eta, new_eta))
            for key, value in old.items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(value[old_eta.argsort()], new[key][new_eta.argsort()],
                                               rtol=0, atol=0, equal_nan=True)

    def test_default_splits(self):
        from types import SimpleNamespace
        self.assertEqual(downstream_split(SimpleNamespace(reader_type="hdf5"), "validation"), "validation")
        self.assertEqual(downstream_split(SimpleNamespace(), "validation"), "test")


if __name__ == "__main__":
    unittest.main()
