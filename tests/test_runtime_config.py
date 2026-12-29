import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from LIE.runtime_config import parse_options, preview, resolve_device


def fake_torch(cuda=False, mps=False):
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


class RuntimeTest(unittest.TestCase):
    def test_macos_defaults_and_opt_out(self):
        with patch.object(sys, "platform", "darwin"):
            small = preview(parse_options([]))
            original = preview(parse_options(["--no-low-memory"]))
        self.assertEqual(small["batch_sizes"], [1])
        self.assertEqual(small["num_workers"], 0)
        self.assertEqual(small["max_video_len"], 4)
        self.assertEqual(small["video_input_bytes_per_batch"], [2408448])
        self.assertEqual((small["trials"], small["epochs"]), (1, 1))
        self.assertEqual(original["batch_sizes"], [16, 32])
        self.assertEqual((original["num_workers"], original["max_video_len"]), (4, 16))
        self.assertEqual((original["trials"], original["epochs"]), (20, 20))

    def test_offline_preview_without_site_packages(self):
        entry = Path(__file__).resolve().parents[1] / "LIE" / "train.py"
        output = subprocess.check_output([
            sys.executable, "-EBS", str(entry), "--dry-run", "--device", "mps",
            "--low-memory", "--num-workers", "2", "--batch-size", "3",
            "--max-video-len", "8", "--epochs", "2", "--trials", "3",
            "--data-list-path", "does-not-exist.json",
        ], text=True, timeout=5)
        settings = json.loads(output)
        self.assertFalse(settings["device_checked"])
        self.assertEqual(settings["device"], "mps")
        self.assertEqual((settings["num_workers"], settings["batch_sizes"]), (2, [3]))
        self.assertEqual(settings["video_input_bytes_per_batch"], [3 * 8 * 3 * 224 * 224 * 4])
        self.assertEqual((settings["trials"], settings["epochs"]), (3, 2))

    def test_device_resolution_with_stubs(self):
        self.assertEqual(resolve_device("cpu", None), "cpu")
        self.assertEqual(resolve_device("auto", fake_torch(True, True)), "cuda")
        self.assertEqual(resolve_device("auto", fake_torch(mps=True)), "mps")
        self.assertEqual(resolve_device("mps", fake_torch(True, True)), "mps")
        old = fake_torch()
        del old.backends.mps
        self.assertEqual(resolve_device("auto", old), "cpu")
        for name in ("mps", "cuda"):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                resolve_device(name, old)

    def test_invalid_settings(self):
        for flag, value in [("--device", "gpu"), ("--batch-size", "0"), ("--epochs", "0"),
                            ("--trials", "-1"), ("--num-workers", "-1"),
                            ("--max-video-len", "0"), ("--max-video-len", "17")]:
            with self.subTest(flag=flag, value=value), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse_options([flag, value])
                self.assertEqual(error.exception.code, 2)
