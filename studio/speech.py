"""Optional streaming speech backend. UTF-8 JSONL over a private pipe."""

import atexit
import base64
import json
import os
import subprocess
import sys
import threading

import numpy as np
from profiles import ROOT


class Bridge:
    def __init__(self):
        self.gate = threading.Lock()
        self.p = None

    def stop(self):
        p = self.p
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        self.p = None

    def start(self):
        if self.p and self.p.poll() is None:
            return
        cmd = (
            json.loads(os.environ["AVATAR_TTS_COMMAND"])
            if os.getenv("AVATAR_TTS_COMMAND")
            else [sys.executable, "-u", str(ROOT / "adapters" / "piper_worker.py")]
        )
        if not isinstance(cmd, list) or not cmd:
            raise ValueError("AVATAR_TTS_COMMAND requires a JSON argument list")
        self.p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def send(self, data):
        self.p.stdin.write(json.dumps(data) + "\n")
        self.p.stdin.flush()

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("Speech worker exited. See optional TTS setup.")
        return json.loads(line)

    def request(self, lang, speed, phrases, abort):
        with self.gate:
            if abort.is_set():
                return
            self.start()
            finished = False
            try:
                self.send(dict(voice=lang, speed=speed, warm=phrases is None))
                while True:
                    msg = self.read()
                    if "error" in msg:
                        raise RuntimeError(msg["error"])
                    if msg.get("done"):
                        finished = True
                        return
                    if msg.get("next"):
                        try:
                            phrase = None if abort.is_set() else next(phrases, None)
                        except BaseException:
                            # The worker is waiting for input. Always finish the pending request.
                            self.send(dict(text=None))
                            raise
                        self.send(dict(text=phrase))
                    elif not abort.is_set():
                        raw = base64.b64decode(msg["pcm"], validate=True)
                        if len(raw) != 1764:
                            raise ValueError("expected 40 ms PCM")
                        guide = msg.get("guide")
                        if guide is not None:
                            guide = (np.float32(guide[0]), *guide[1:])
                        yield raw, guide
            except (BrokenPipeError, OSError, json.JSONDecodeError):
                finished = True
                self.stop()
                raise
            finally:
                # Do not let unread audio cross into the next turn. Drain at most
                # the current phrase, or terminate the worker on a protocol error.
                if not finished:
                    try:
                        while True:
                            msg = self.read()
                            if msg.get("done"):
                                break
                            if msg.get("next"):
                                self.send(dict(text=None))
                    except Exception:
                        self.stop()


bridge = Bridge()
atexit.register(bridge.stop)


def warm_voice(lang):
    list(bridge.request(lang, 1.0, None, threading.Event()))


class voice:
    def __init__(self, lang):
        self.lang = lang

    def frames(self, text, speed, abort):
        phrases = iter([text]) if isinstance(text, str) else iter(text)
        yield from bridge.request(self.lang, speed, phrases, abort)
