"""The hyperparameter path must follow the environment at call time.

It used to be read into a module-level constant at import. --retune-on-ga sets
NEURO_HYPERPARAMS_PATH after src.ann_model is already imported, so the re-tuned
values were written, never read, and every evaluation silently reused the
full-feature hyperparameters. The failure produced plausible numbers rather
than an error -- the MSEs came back byte-identical to the untuned run -- so it
is worth a test rather than a comment.
"""

import json
import os
import tempfile
import unittest

from src.ann_model import hyperparams_path, load_hyperparams


class HyperparamsPathTests(unittest.TestCase):

    def setUp(self):
        self._saved = os.environ.get("NEURO_HYPERPARAMS_PATH")

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("NEURO_HYPERPARAMS_PATH", None)
        else:
            os.environ["NEURO_HYPERPARAMS_PATH"] = self._saved

    def test_follows_env_changes_after_import(self):
        os.environ["NEURO_HYPERPARAMS_PATH"] = "a/first.json"
        self.assertEqual(hyperparams_path(), "a/first.json")
        # The case that broke: changed after the module was imported.
        os.environ["NEURO_HYPERPARAMS_PATH"] = "b/second.json"
        self.assertEqual(hyperparams_path(), "b/second.json")

    def test_values_are_actually_reloaded(self):
        with tempfile.TemporaryDirectory() as d:
            one = os.path.join(d, "one.json")
            two = os.path.join(d, "two.json")
            json.dump({"hidden1": 32, "batch_size": 8}, open(one, "w"))
            json.dump({"hidden1": 128, "batch_size": 32}, open(two, "w"))

            os.environ["NEURO_HYPERPARAMS_PATH"] = one
            self.assertEqual(load_hyperparams()["hidden1"], 32)
            os.environ["NEURO_HYPERPARAMS_PATH"] = two
            self.assertEqual(load_hyperparams()["hidden1"], 128)

    def test_falls_back_to_defaults_when_absent(self):
        os.environ["NEURO_HYPERPARAMS_PATH"] = "does/not/exist.json"
        hp = load_hyperparams()
        self.assertIn("hidden1", hp)
        self.assertIn("lr", hp)


if __name__ == "__main__":
    unittest.main()
