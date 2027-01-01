import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import gradio as gr


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gradio"))

spec = importlib.util.spec_from_file_location(
    "t2v_lightweight",
    Path(__file__).resolve().parents[1] / "gradio" / "t2v_lightweight.py",
)
t2v_lightweight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t2v_lightweight)


class T2VGpuLimitTests(unittest.TestCase):
    def test_smoke_test_resolution_and_frames_are_defaults(self):
        config = t2v_lightweight.build_interface().get_config_file()
        components = [component["props"] for component in config["components"]]
        resolution = next(
            item for item in components if item.get("label") == "Resolution"
        )
        frames = next(item for item in components if item.get("label") == "Frames")

        self.assertEqual(resolution["value"], t2v_lightweight.SAFE_RESOLUTION)
        self.assertEqual(frames["value"], t2v_lightweight.SAFE_FRAME_COUNT)

    def test_larger_resolution_warns_of_driver_timeout(self):
        warning = t2v_lightweight.resolution_warning(
            "384x256 (Tiny Widescreen)",
            16,
        )

        self.assertIn("timeout risk", warning)
        self.assertIn("128x128 and 8 frames", warning)

    def test_launch_timeout_returns_restart_instructions(self):
        class TimedOutPipeline:
            def disable_vae_tiling(self):
                pass

            def enable_vae_slicing(self):
                pass

            def __call__(self, **kwargs):
                raise RuntimeError(
                    "CUDA error: the launch timed out and was terminated"
                )

        with patch.object(
            t2v_lightweight,
            "load_pipeline",
            return_value=TimedOutPipeline(),
        ):
            with self.assertRaises(gr.Error) as raised:
                t2v_lightweight.generate_video(
                    "smoke test",
                    t2v_lightweight.SAFE_RESOLUTION,
                    8,
                    "Slicing (default)",
                    "None",
                    42,
                    progress=lambda *args, **kwargs: None,
                )

        self.assertIn("restart the app", str(raised.exception).lower())
        self.assertIn("128x128", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
