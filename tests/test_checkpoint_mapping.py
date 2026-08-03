import inspect
import unittest

import torch

from tools.audit_checkpoint_compatibility import (
    INHERITED_COMPONENTS,
    classify_state_dict_mapping,
    max_abs_differences,
)
from tools.audit_real_model import (
    OFFICIAL_BACKBONE_REMOTE_PATH,
    OFFICIAL_BACKBONE_SHA256,
    OFFICIAL_TASK_REMOTE_PATH,
    OFFICIAL_TASK_SHA256,
    strict_load,
)


class TestCheckpointMapping(unittest.TestCase):
    def test_official_weight_identities_are_pinned(self):
        self.assertEqual(OFFICIAL_BACKBONE_REMOTE_PATH, "checkpoints/unimed_clip_vit_b16.pt")
        self.assertEqual(
            OFFICIAL_TASK_REMOTE_PATH,
            "BUSI_10/trained_models/seed666/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth",
        )
        self.assertEqual(len(OFFICIAL_BACKBONE_SHA256), 64)
        self.assertEqual(len(OFFICIAL_TASK_SHA256), 64)

    def test_exact_mapping_is_fully_classified(self):
        source = {"weight": torch.ones(2, 2), "bias": torch.zeros(2)}
        target = {key: value.clone() for key, value in source.items()}
        report = classify_state_dict_mapping(source, target)
        self.assertEqual(report["exact_match_keys"], ["bias", "weight"])
        for category in (
            "renamed_equivalent_keys",
            "gi_new_keys",
            "missing_source_keys",
            "unexpected_checkpoint_keys",
            "shape_mismatch_keys",
            "ignored_keys",
        ):
            self.assertEqual(report[category], [])

    def test_new_missing_and_shape_mismatch_are_not_hidden(self):
        source = {"same": torch.ones(2), "missing": torch.ones(1), "shape": torch.ones(2)}
        target = {"same": torch.ones(2), "new": torch.ones(1), "shape": torch.ones(3)}
        report = classify_state_dict_mapping(source, target)
        self.assertEqual(report["gi_new_keys"], ["new"])
        self.assertEqual(report["missing_source_keys"], ["missing"])
        self.assertEqual(report["shape_mismatch_keys"], ["shape"])

    def test_strict_load_rejects_unclassified_difference(self):
        module = torch.nn.Linear(2, 2)
        with self.assertRaises(RuntimeError):
            strict_load(module, {"weight": torch.ones_like(module.weight)})

    def test_strict_false_is_not_used_by_audit_loader(self):
        source = inspect.getsource(strict_load)
        self.assertNotIn("strict=False", source)
        self.assertIn("strict=True", source)

    def test_required_inherited_components_are_explicit(self):
        required = {
            "q_proj", "k_proj", "v_proj", "norm_k", "norm_v", "out_proj",
            "gate", "proj_vis_down", "proj_vis_up", "proj_txt_down",
            "proj_txt_up", "mask_head", "upscale",
        }
        self.assertEqual(set(INHERITED_COMPONENTS), required)


if __name__ == "__main__":
    unittest.main()
