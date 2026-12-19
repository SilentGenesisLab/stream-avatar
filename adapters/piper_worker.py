"""Incremental two-stage Piper synthesis. No user text leaves the local process."""

import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studio"))
import numpy as np
import onnxruntime as ort
from piper_tts import PiperConfig, PiperVoice
from profiles import MODELS

VOICES = MODELS / "voices"
RATE = 22050
UNIT = 882  # exactly 40 milliseconds


def phrases(text, voice):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x09\x0b-\x1f\[\]<>]", " ", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    cut = 68 if voice == "zh" else 175
    for line in re.split(r"\n+|(?<=[。!?;])\s*|(?<=\.)\s+", text):
        line = line.strip()
        while line:
            j = len(line)
            if j > cut:
                j = max(line.rfind(c, cut // 3, cut) for c in (",", "、", " ", ":"))
                j = j + 1 if j >= 0 else cut
            part = line[:j].strip()
            if any(c.isalnum() for c in part):
                yield part
            line = line[j:].strip()


class Speech:
    def __init__(self, voice):
        if voice not in ("zh", "es"):
            raise ValueError("voice")
        self.voice = voice
        cfg = PiperConfig.from_dict(
            json.loads((VOICES / (voice + ".json")).read_text(encoding="utf-8"))
        )
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 3
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def load(name):
            return ort.InferenceSession(
                str(VOICES / (voice + "." + name + ".onnx")),
                sess_options=opt,
                providers=["CPUExecutionProvider"],
            )

        self.phon = PiperVoice(load("encoder"), cfg)
        self.decoder = load("decoder")
        assert cfg.sample_rate == RATE

    def tokens(self, text, speed):
        if not 0.7 <= speed <= 1.4:
            raise ValueError("speed")
        cfg = self.phon.config
        for part in phrases(text, self.voice):
            for phones in self.phon.phonemize(part):
                ids = self.phon.phonemes_to_ids(phones)
                if len(ids) < 3:
                    continue
                ix = np.asarray([ids], dtype=np.int64)
                scales = np.float32(
                    [cfg.noise_scale, cfg.length_scale / speed, cfg.noise_w_scale]
                )
                z, ticks = self.phon.session.run(
                    None,
                    dict(input=ix, input_lengths=np.int64([len(ids)]), scales=scales),
                )
                if z.shape[-1]:
                    yield z, ticks, ids

    def decode(self, z):
        return self.decoder.run(None, {"z": np.ascontiguousarray(z)})[0].reshape(-1)

    def blocks(self, z, margin=15):
        # Crop both context margins. Only samples with the correct absolute time are emitted.
        n = z.shape[-1]
        i = 0
        while i < n:
            j = min(n, i + (16 if i == 0 else 32))
            a = max(0, i - margin)
            b = min(n, j + margin)
            wave = self.decode(z[:, :, a:b])
            if len(wave) != (b - a) * 256:
                raise RuntimeError("unexpected decoder hop")
            yield wave[(i - a) * 256 : (j - a) * 256]
            i = j

    def frames(self, text, speed, abort):
        from articulation import Planner

        plan = Planner(self.voice, speed)
        streamed = not isinstance(text, str)
        chunks = text if streamed else (text,)

        def pending():
            for line in chunks:
                if abort.is_set():
                    return
                yield from self.tokens(line, speed)

        for z, ticks, ids in pending():
            if abort.is_set():
                return
            plan.begin(ids, self.phon.config, ticks, z.shape[-1] * 256)
            for x in self.blocks(z):
                if abort.is_set():
                    return
                raw = np.rint(x.clip(-1, 1) * 32767.0).astype("<i2").tobytes()
                yield from plan.accept(raw)
            yield from plan.accept(
                bytes(round((0.075 if streamed else 0.105) * RATE) * 2), True
            )
        if abort.is_set():
            return
        if plan.offset == 0:
            raise ValueError("no audio")
        pad = round(0.15 * RATE)
        yield from plan.accept(bytes((pad + (-(plan.offset + pad)) % UNIT) * 2), True)


@lru_cache(maxsize=2)
def voice(name):
    return Speech(name)


def reply(**row):
    print(json.dumps(row), flush=True)


def run():
    import base64
    import threading

    def lines():
        while True:
            reply(next=True)
            s = json.loads(input()).get("text")
            if s is None:
                return
            yield s

    for raw in sys.stdin:
        try:
            cmd = json.loads(raw)
            v = voice(cmd["voice"])
            if not cmd.get("warm"):
                for pcm, (w, c, e, h) in v.frames(
                    lines(), cmd["speed"], threading.Event()
                ):
                    reply(
                        pcm=base64.b64encode(pcm).decode("ascii"),
                        guide=[w.tolist(), float(c), float(e), float(h)],
                    )
        except Exception as exc:
            reply(error=str(exc))
        reply(done=True)


if __name__ == "__main__":
    run()
