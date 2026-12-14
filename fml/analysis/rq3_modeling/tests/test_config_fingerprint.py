import importlib
import unittest


class FitConfigurationFingerprintTests(unittest.TestCase):
    def test_training_outcomes_do_not_change_the_fit_configuration_hash(self):
        fingerprint = importlib.import_module("config_fingerprint")
        first = {
            "seed": 42, "epochs": 20, "learning_rate": 0.001,
            "nested": {"final_train_loss": 0.5, "epoch_train_losses": [1.0, 0.5]},
        }
        second = {
            "seed": 42, "epochs": 20, "learning_rate": 0.001,
            "nested": {"final_train_loss": 0.4, "epoch_train_losses": [0.9, 0.4]},
        }
        self.assertNotEqual(first, second)
        self.assertEqual(
            fingerprint.fit_configuration_hash(first),
            fingerprint.fit_configuration_hash(second),
        )

    def test_hyperparameter_changes_change_fit_configuration_hash(self):
        fingerprint = importlib.import_module("config_fingerprint")
        first = {"seed": 42, "epochs": 20, "learning_rate": 0.001, "epoch_train_losses": [0.5]}
        changed = {"seed": 42, "epochs": 20, "learning_rate": 0.002, "epoch_train_losses": [0.3]}
        self.assertNotEqual(
            fingerprint.fit_configuration_hash(first),
            fingerprint.fit_configuration_hash(changed),
        )
