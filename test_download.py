import os
import runpy
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch


class DownloadTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(os.environ, {"VERITY_MODEL": directory.name})
        env.start()
        self.addCleanup(env.stop)
        self.content = b"fixture model"
        files = patch("integrity.FILES", [("model.onnx", sha256(self.content).hexdigest())])
        files.start()
        self.addCleanup(files.stop)
        self.script = Path(__file__).with_name("download.py")

    def download(self, content):
        with patch(
            "urllib.request.urlretrieve",
            side_effect=lambda url, destination: destination.write_bytes(content),
        ):
            runpy.run_path(str(self.script), run_name="__main__")

    def test_bad_download_removes_partial_and_preserves_existing_file(self):
        model = self.root / "model.onnx"
        model.write_bytes(b"previous contents")
        with self.assertRaisesRegex(RuntimeError, "Unexpected model checksum"):
            self.download(b"unexpected response")
        self.assertFalse((self.root / "model.part").exists())
        self.assertEqual(model.read_bytes(), b"previous contents")

    def test_good_download_moves_verified_file_into_place(self):
        self.download(self.content)
        self.assertEqual((self.root / "model.onnx").read_bytes(), self.content)
        self.assertFalse((self.root / "model.part").exists())
