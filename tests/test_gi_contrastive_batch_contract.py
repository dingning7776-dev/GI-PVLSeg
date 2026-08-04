import unittest

from tests.stage6_test_utils import tiny_batch, tiny_training_stack
from tests.test_gi_training_step import run_step


class TestGIContrastiveBatchContract(unittest.TestCase):
    def setUp(self):
        self.stack = tiny_training_stack()

    def test_batch_one_disables_both_contrastive_terms(self):
        result = run_step(self.stack, tiny_batch(1))
        self.assertFalse(result.log["global_softcon_active"])
        self.assertFalse(result.log["local_softcon_active"])
        self.assertEqual(result.log["loss_global_softcon"], 0.0)
        self.assertEqual(result.log["loss_ulsg_local_softcon"], 0.0)
        self.assertEqual(result.log["contrastive_batch_size"], 0)

    def test_batch_two_enables_nonzero_contrastive_terms(self):
        result = run_step(self.stack, tiny_batch(2))
        self.assertTrue(result.log["global_softcon_active"])
        self.assertTrue(result.log["local_softcon_active"])
        self.assertGreater(result.log["loss_global_softcon"], 0.0)
        self.assertGreater(result.log["loss_ulsg_local_softcon"], 0.0)
        self.assertEqual(result.log["contrastive_batch_size"], 2)

    def test_accumulation_does_not_create_contrastive_batch(self):
        first = run_step(self.stack, tiny_batch(1), accumulation=2)
        second = run_step(self.stack, tiny_batch(1), accumulation=2)
        for result in (first, second):
            self.assertFalse(result.log["global_softcon_active"])
            self.assertFalse(result.log["local_softcon_active"])
            self.assertEqual(result.log["actual_batch_size"], 1)
            self.assertEqual(result.log["contrastive_batch_size"], 0)
        self.assertTrue(second.optimizer_stepped)


if __name__ == "__main__":
    unittest.main()
