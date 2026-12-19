"""Bounded speech -> lip renderer -> browser. No pre-rendered audio input."""

import json
import secrets
import shutil
import struct
import subprocess
import tempfile
import time
import wave
from collections import deque
from pathlib import Path
from queue import Full, Queue
from threading import Event, Thread

ROOT = Path(__file__).resolve().parent
DEST = ROOT.parent / "generated"
outputs = {}
clock = time.perf_counter


def packet(ws, state, **args):
    ws.send(json.dumps(dict(state=state, **args), ensure_ascii=False))


class Source:
    def __init__(self, options):
        self.q = Queue(maxsize=40)
        self.close = Event()
        self.options = options
        self.first = self.total = None
        self.start = clock()
        self.worker = Thread(target=self.produce, daemon=True)
        self.worker.start()

    def put(self, value):
        while not self.close.is_set():
            try:
                self.q.put(value, timeout=0.1)
                return
            except Full:
                pass

    def produce(self):
        try:
            from speech import voice

            v = voice(self.options["voice"])
            for pcm in v.frames(
                self.options["text"], self.options["speed"], self.close
            ):
                if self.close.is_set():
                    return
                if self.first is None:
                    self.first = round((clock() - self.start) * 1000)
                self.put(pcm)
            self.total = round((clock() - self.start) * 1000)
            self.put(None)
        except Exception as e:
            self.put(e)

    def __iter__(self):
        while True:
            x = self.q.get(timeout=45)
            if x is None:
                return
            if isinstance(x, Exception):
                raise x
            yield x

    def stop(self):
        self.close.set()
        self.worker.join(timeout=1.0)


class Export:
    def __init__(self, actor):
        self.tag = (
            time.strftime("%Y%m%d-%H%M%S")
            + "-"
            + str(actor).zfill(2)
            + "-"
            + secrets.token_hex(8)
        )
        self.proc = self.wav = None
        self.q = Queue(maxsize=20)
        self.error = None
        self.tmp = tempfile.TemporaryDirectory(prefix="lip-", dir=DEST)
        self.path = Path(self.tmp.name)
        self.thread = Thread(target=self.encode, daemon=True)
        self.thread.start()

    def submit(self, item):
        if self.error:
            raise self.error
        self.q.put(item, timeout=6)

    def encode(self):
        try:
            self.proc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-threads",
                    "2",
                    "-f",
                    "mjpeg",
                    "-framerate",
                    "25",
                    "-i",
                    "pipe:0",
                    "-filter_threads",
                    "2",
                    "-vf",
                    "scale=in_range=full:out_range=limited,format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "15",
                    str(self.path / "video.mp4"),
                ],
                stdin=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            with wave.open(str(self.path / "voice.wav"), "wb") as wav:
                wav.setparams((1, 2, 22050, 0, "NONE", ""))
                while True:
                    item = self.q.get(timeout=60)
                    if item is None:
                        break
                    img, pcm = item
                    self.proc.stdin.write(img)
                    wav.writeframesraw(pcm)
            self.proc.stdin.close()
            if self.proc.wait(timeout=15):
                raise RuntimeError("video encode")
        except Exception as e:
            self.error = e
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()

    def finish(self):
        self.submit(None)
        self.thread.join(timeout=22)
        if self.error:
            raise self.error
        if self.thread.is_alive():
            raise RuntimeError("video timeout")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-nostdin",
                "-i",
                str(self.path / "video.mp4"),
                "-i",
                str(self.path / "voice.wav"),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(self.path / "out.mp4"),
            ],
            check=True,
            timeout=45,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        urls = {}
        for ext, src in [("mp4", "out.mp4"), ("wav", "voice.wav")]:
            path = DEST / (self.tag + "." + ext)
            (self.path / src).replace(path)
            key = "/output/" + path.name
            outputs[key] = path
            urls[ext] = key
        return urls

    def cleanup(self):
        if self.thread.is_alive():
            try:
                self.q.put(None, timeout=2)
            except Full:
                pass
            self.thread.join(3)
            if self.thread.is_alive() and self.proc:
                self.proc.kill()
                self.thread.join(2)
        self.tmp.cleanup()


def talk(ws, cfg, start_model, source=None):
    text = cfg.get("text", "")
    speed = float(cfg.get("speed", 1.0))
    if not (
        isinstance(text, str)
        and 0 < len(text) <= 2000
        and (source is not None or any(c.isalnum() for c in text))
        and cfg.get("voice") in ("zh", "es")
        and 0.7 <= speed <= 1.4
    ):
        packet(ws, "error", message="请检查音色、语速和文字，最多支持 2,000 字。")
        return
    save = cfg.get("export") is True
    if save and not shutil.which("ffmpeg"):
        packet(ws, "error", message="未找到 FFmpeg。可关闭保存选项后直接试播。")
        return
    packet(ws, "loading")
    # Load the voice alongside the avatar. The producer runs at most 1.6 seconds ahead.
    if source is None:
        source = Source(dict(text=text, speed=speed, voice=cfg["voice"]))
    sink = None
    try:
        live, gpu = start_model()
        from scipy.signal import resample_poly
        from streaming import encode, np

        packet(ws, "ready", gpu=gpu)
        if save:
            DEST.mkdir(exist_ok=True)
            sink = Export(live.actor.id)
        n = 0
        pending = deque()
        acked = -1
        first = True

        def feed(item):
            nonlocal n, acked
            raw = item[0] if item is not None else None
            if item is not None:
                pending.append(item)
            if not pending:
                return
            # Lip inference receives a 16 kHz copy; the original 22.05 kHz samples drive playback and export.
            t = clock()
            if raw is None:
                x = np.zeros(640, dtype=np.float32)
            else:
                x = resample_poly(
                    np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0,
                    320,
                    441,
                ).astype(np.float32)
            im = live.push(
                x, pending[0][1], pending[1][1] if len(pending) > 1 else None
            )
            if im is None:
                return
            b = encode(im)
            pcm, _ = pending.popleft()
            if sink:
                sink.submit((b, pcm))
            ws.send(struct.pack("<If", n, (clock() - t) * 1000) + pcm + b)
            n += 1
            while n - acked - 1 >= 11:
                ack = ws.recv(timeout=12)
                if not isinstance(ack, bytes) or len(ack) != 4:
                    raise ValueError("bad ack")
                idx = struct.unpack("<I", ack)[0]
                if idx != acked + 1 or idx >= n:
                    raise ValueError("bad sequence")
                acked = idx

        for pcm in source:
            if first:
                packet(ws, "speech", first=source.first)
                first = False
            feed(pcm)
        for _ in range(live.lag - 1):
            feed(None)
        assert n > 0 and not pending
        packet(ws, "end", frames=n, total=source.total)
        urls = sink.finish() if sink else {}
        packet(ws, "saved", **urls)
        try:
            while ws.recv(timeout=20) != "played":
                pass
        except TimeoutError:
            pass
    finally:
        source.stop()
        if sink:
            sink.cleanup()
