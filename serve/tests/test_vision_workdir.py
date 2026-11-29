"""The vision work folder: kept by an unload, removed at shutdown, made again when something else removed it."""
from __future__ import annotations

import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.errors import EngineError  # noqa: E402
from serve.engine.vision import EngineVision, Vision  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"


class Encodes:
    """The encoder's side of ENC on both paths: each image file read, its embeddings written, one OK line each."""

    def __init__(self):
        self.images = []

    def one(self, img, out):
        self.images.append(img.read_bytes())
        out.write_bytes(b"rows")
        return "OK 7 2 2 5"

    def encode_images(self, jobs):
        return [self.one(img, out) for img, out in jobs]


def sidecar(enc):
    v = Vision({"vision_bin": "basalt-vision", "model": "m.basalt"}, start=False)
    v._enc = enc.one
    return v


def dynamic(enc):
    v = EngineVision({})
    v.attach(enc)
    return v


class WorkDir(unittest.TestCase):
    def test_shutdown_removes_the_folder_and_an_unload_keeps_it(self):
        v = Vision({"vision_bin": "basalt-vision", "model": "m.basalt"}, start=False)
        (v.dir / "k.sve").write_bytes(b"e")
        v.unload()                                   # the cache outlives an unload
        self.assertTrue((v.dir / "k.sve").is_file())
        v.close()
        self.assertFalse(v.dir.exists())
        v.close()                                    # a second close finds nothing to remove

    def test_shutdown_removes_the_in_engine_encoders_folder(self):
        v = EngineVision({})
        (v.dir / "k.sve").write_bytes(b"e")
        v.unload()
        self.assertTrue(v.dir.is_dir())
        v.close()
        self.assertFalse(v.dir.exists())

    def test_owned_log_is_closed_on_close_and_start_failure_cleans_up_child(self):
        with tempfile.TemporaryDirectory() as d:
            log_path = Path(d) / "vision.log"
            v = Vision({"vision_bin": "basalt-vision", "model": "m.basalt"}, log=str(log_path), start=False)
            log_fp = v._log
            self.assertFalse(log_fp.closed)
            v.close()
            self.assertTrue(log_fp.closed)
            log_path.unlink()

            # A sidecar that prints VIDEO and then exits (no READY) must be cleaned up, along with its log & workdir.
            proc = mock.Mock()
            proc.stdin = io.StringIO()
            proc.stdout = io.StringIO("VIDEO on fake\n")
            proc.stderr = None
            proc.poll.return_value = None
            with mock.patch("serve.engine.vision.lifeline.popen", return_value=proc):
                with self.assertRaisesRegex(RuntimeError, "did not start"):
                    Vision({"vision_bin": "basalt-vision", "model": "m.basalt"}, log=str(log_path), start=True)
            proc.kill.assert_called_once()
            proc.wait.assert_called_once()
            self.assertTrue(proc.stdin.closed)
            self.assertTrue(proc.stdout.closed)
            log_path.unlink()

    def test_broken_pipe_in_enc_and_encv_marks_stopped_and_raises_value_error(self):
        class BrokenStdin:
            closed = False

            def write(self, _):
                raise BrokenPipeError("pipe closed")

            def flush(self):
                pass

            def close(self):
                self.closed = True

        for kind in ("image", "video"):
            with self.subTest(kind=kind):
                v = Vision({"vision_bin": "basalt-vision", "model": "m.basalt"}, start=False)
                try:
                    proc = mock.Mock()
                    proc.stdin = BrokenStdin()
                    proc.stdout = io.StringIO()
                    proc.stderr = None
                    proc.poll.return_value = None
                    v.proc = proc
                    v.stopped = False
                    with self.assertRaisesRegex(ValueError, "the vision encoder stopped"):
                        if kind == "image":
                            v.encode([b"\x89PNG\r\n\x1a\n"])
                        else:
                            v.encode_media([("video", b"clip", {})])
                    self.assertTrue(v.stopped)
                    self.assertFalse(v.alive())
                    self.assertIsNone(v.proc)
                    self.assertTrue(proc.stdin.closed)
                    self.assertTrue(proc.stdout.closed)
                    self.assertEqual(list(v.dir.glob("*.part")), [])
                finally:
                    v.close()

    def each_path(self):
        for make in (sidecar, dynamic):
            with self.subTest(path=make.__name__):
                enc = Encodes()
                v = make(enc)
                try:
                    yield v, enc
                finally:
                    v.close()

    def test_a_folder_removed_while_the_server_waits_is_made_again(self):
        # Windows' disk cleanup removes empty folders in %TEMP%: a server that waited hours for its first image lost its
        # folder, and every image failed with FileNotFoundError until a restart
        for v, enc in self.each_path():
            shutil.rmtree(v.dir)
            combined, counts = v.encode([PNG])
            self.assertEqual((combined.read_bytes(), counts), (b"rows", [7]))
            self.assertTrue(v.dir.is_dir())
            # and again once images are cached: the embeddings went with the folder, so the image is encoded again
            shutil.rmtree(v.dir)
            combined, counts = v.encode([PNG])
            self.assertEqual((combined.read_bytes(), counts), (b"rows", [7]))
            self.assertEqual(enc.images, [PNG, PNG])
            self.assertEqual(len(v.cache), 1)

    def test_a_cached_embeddings_file_that_went_is_encoded_again(self):
        for v, enc in self.each_path():
            v.encode([PNG])
            v.encode([PNG])                              # cached: not encoded again
            self.assertEqual(enc.images, [PNG])
            for f in v.dir.glob("*.sve"):
                if not f.name.startswith("req-"):
                    f.unlink()
            combined, _ = v.encode([PNG])
            self.assertEqual(combined.read_bytes(), b"rows")
            self.assertEqual(enc.images, [PNG, PNG])
            self.assertEqual(v.cache_bytes, len(b"rows"))

    def test_a_work_file_that_cannot_be_written_is_the_servers_error(self):
        # an OSError is the server's fault, an EngineError (a 500 with its text), not a connection dropped mid-request
        for v, enc in self.each_path():
            with mock.patch.object(Path, "write_bytes", side_effect=OSError(28, "No space left on device")):
                with self.assertRaisesRegex(EngineError, "work files.*No space left"):
                    v.encode([PNG])
            self.assertEqual(v.pinned, {})               # the request's pins are given back
            self.assertEqual(enc.images, [])


if __name__ == "__main__":
    unittest.main()
