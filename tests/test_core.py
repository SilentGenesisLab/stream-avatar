"""Deterministic CPU checks, without local data or model downloads."""

import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studio"))
import jobs
import profiles
from chat_session import Cancelled, Turn, split, validate
from local_llm import prompt
from speech import Bridge


class TrainingTests(unittest.TestCase):
    def test_profile_published_only_when_complete(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(profiles, "DATA", Path(d)),
            patch.object(profiles, "ACTORS", Path(d) / "actors"),
        ):
            folder = profiles.ACTORS / "1234"
            folder.mkdir(parents=True)
            (folder / "profile.json").write_text(
                json.dumps(dict(name="Test", version=1, id=1234))
            )
            self.assertEqual(profiles.registry(), {})
            for f in (
                "body.mp4",
                "cover.jpg",
                "idle.mp4",
                "points.npy",
                "contour.npy",
                "positions.npy",
                "rest.npy",
                "adapt.pt",
                "fine.pt",
            ):
                (folder / f).touch()
            self.assertEqual(profiles.registry()[1234].name, "Test")

    def test_names(self):
        for s in ["<script>", "../a", "...", "a\\b", "a" * 33, " "]:
            with self.assertRaises(ValueError):
                profiles.check_name(s)
        self.assertEqual(profiles.check_name(" 小岚-02 "), "小岚-02")

    def test_preflight(self):
        uri = "/api/train?name=Test&preset=standard"
        headers = {"Content-Length": "1024"}
        lock = threading.Lock()
        self.assertEqual(jobs.launch(None, headers, uri, lock)[0], 400)
        headers["X-Avatar-Consent"] = "yes"
        with lock:
            self.assertEqual(jobs.launch(None, headers, uri, lock)[0], 409)
        headers["Content-Length"] = str(jobs.LIMIT + 1)
        self.assertEqual(jobs.launch(None, headers, uri, lock)[0], 400)

    def test_broken_upload(self):
        lock = threading.Lock()
        with tempfile.TemporaryDirectory() as d, patch.object(jobs, "DATA", Path(d)):
            headers = {"Content-Length": "16", "X-Avatar-Consent": "yes"}
            code, _ = jobs.launch(
                io.BytesIO(b"oops"), headers, "/api/train?name=ok&preset=quick", lock
            )
            self.assertEqual(code, 400)
            self.assertFalse(lock.locked())
            self.assertFalse(list(Path(d).iterdir()))


class ConversationTests(unittest.TestCase):
    def test_decimal_split(self):
        parts, tail = split("结果是3.", True, True)
        self.assertFalse(parts)
        self.assertEqual(split(tail + "14。", True, True)[0], ["结果是3.14。"])
        self.assertEqual(
            split("Hola. Buenos días", False, True, True)[0], ["Hola.", "Buenos días"]
        )

    def test_invalid_request(self):
        v = dict(text="你好", client="user-0123", turn=1, voice="zh")
        for defect in (
            dict(turn=0),
            dict(voice="unknown"),
            dict(history=[["empty"]]),
            dict(text=" "),
            dict(phase=-1),
        ):
            with self.assertRaises(ValueError):
                validate({**v, **defect})
        v["export"] = True
        validate(v)
        self.assertFalse(v["export"])
        self.assertEqual(prompt(v)[-1]["content"], "你好")

    def test_cancel_is_terminal(self):
        t = Turn(None, dict(client="test", turn=2))
        t.cancel()
        with self.assertRaises(Cancelled):
            t.send(b"late frame")
        with self.assertRaises(Cancelled):
            t.recv(0.5)

    def test_interrupted_phrase_unblocks_worker(self):
        b = Bridge()

        def phrases():
            raise Cancelled
            yield

        sent = []
        b.start = lambda: None
        b.send = sent.append
        b.read = iter([dict(next=True), dict(done=True)]).__next__
        with self.assertRaises(Cancelled):
            list(b.request("zh", 1, phrases(), threading.Event()))
        self.assertEqual(sent[-1], {"text": None})
        self.assertFalse(b.gate.locked())


if __name__ == "__main__":
    unittest.main()
