"""No GPU, training, checkpoint, or real ONNX model required."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from mjlab_microduck import export
from mjlab_microduck.wonderduck import infer_velocity as replay


class PolicyContractTest(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        self.session.get_inputs.return_value = [SimpleNamespace(shape=[1, 61], type="tensor(float)")]
        self.session.get_outputs.return_value = [SimpleNamespace(shape=[1, 14], type="tensor(float)")]
        factory = patch.object(replay.ort, "InferenceSession", return_value=self.session)
        factory.start()
        self.addCleanup(factory.stop)

    def load(self, task, **metadata):
        self.session.get_modelmeta.return_value.custom_metadata_map = metadata
        return replay.load_session("test.onnx", task=task)

    def test_matching_and_legacy_policy(self):
        self.assertEqual(replay.TASK_NAMES.keys(), replay.TASK_IDS.keys())
        self.assertIs(self.load("sitstand", task_id="Mjlab-SitStand-Flat-Wonderduck"), self.session)
        self.assertIs(self.load("stand"), self.session)

    def test_same_shape_different_task(self):
        with self.assertRaisesRegex(ValueError, "SitStand.*ground-pick"):
            self.load("ground-pick", task_id="Mjlab-SitStand-Flat-Wonderduck")

    def test_kick_mismatch_before_wrapper(self):
        self.session.get_modelmeta.return_value.custom_metadata_map = {
            "task_id": "Mjlab-BallKick-Right-Flat-Wonderduck"
        }
        with self.assertRaisesRegex(ValueError, "Right.*ball-kick-left"):
            replay.load_session("test.onnx", "left", task="ball-kick-left")

    def test_dummy_export_rejected_before_backend_setup(self):
        with patch.object(export, "configure_torch_backends") as setup:
            for agent in ("zero", "random"):
                with self.subTest(agent=agent), self.assertRaisesRegex(ValueError, "trained agent"):
                    export.run_export("Mjlab-Velocity-Flat-Wonderduck", export.ExportConfig(agent=agent))
            setup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
