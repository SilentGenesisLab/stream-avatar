"""Rolling lip inference. One call per 40 ms audio frame."""

from collections import deque

import cv2
import numpy as np
import torch
from geometry import source_ids
from runtime import Fast
from torch.nn import functional as F

FRAME = 640


class Model(Fast):
    def __init__(self, profile):
        super().__init__(profile)
        self.positions = np.load(profile.file("positions.npy"), allow_pickle=False)
        self.window = torch.hann_window(400, device="cuda")
        self.fb = torch.as_tensor(
            self.front.pre.mel_filters.T, dtype=torch.float32, device="cuda"
        ).contiguous()
        self.rest = np.load(profile.file("rest.npy"), allow_pickle=False)

    @torch.inference_mode()
    def audio(self, a):
        # Same log mel spectrogram and 30 s pad as the frozen front end; skip FFT over the unused tail.
        s = torch.from_numpy(a).cuda()
        s = F.pad(s, (0, 480))
        sp = torch.stft(s, 400, 160, window=self.window, return_complex=True)[
            :, : len(a) // 160 + 2
        ]
        mel = (self.fb @ sp.abs().square()).clamp_min_(1e-10).log10_()
        mel = F.pad(mel, (0, 3000 - mel.shape[-1]), value=-10)
        mel = (torch.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0
        layers = self.front.enc(
            mel[None].half(), output_hidden_states=True
        ).hidden_states
        h = torch.stack(
            [layers[j][0, : len(a) // 320] for j in (2, 3, 1, 4)], dim=1
        ).float()
        return h.view(-1, 2, 4, 384).mean(1)

    @torch.inference_mode()
    def estimate(self, a, lag):
        h = self.audio(a)
        h = h - h.mean(0, keepdim=True)
        # Temporal student kernel covers three past and three future frames.
        z = []
        for m, r in self.bag:
            x = h[:, : r["k"], :].flatten(1)
            z.append(m(((x - r["mu"]) / r["sd"]).clamp(-5, 5))[-lag])
        return torch.stack(z).mean(0)


class Live:
    def __init__(self, m, actor, delay=6, history=120, gate=True):
        assert delay >= 2 and delay <= history < 740
        self.model = m
        self.actor = actor
        self.lag = delay
        self.gate = gate
        self.buf = deque(maxlen=history)
        self.i = 0
        self.base = source_ids(2 * round(len(actor.p) * 25 / 24), actor.p)
        self.rest = torch.tensor(m.rest[actor.id], device="cuda")
        self.mix = 0.0
        self.last = None
        self.last_silence = 1.0
        self.last_close = None
        self.jaw_history = []
        self.texture_history = []

    @torch.inference_mode()
    def push(self, samples, guide_row=None, next_row=None):
        assert samples.shape == (FRAME,) and samples.dtype == np.float32
        self.buf.append(samples.copy())
        if len(self.buf) < self.lag:
            return None
        a = np.concatenate(self.buf)
        pos = len(a) - self.lag * FRAME
        energy = float(np.sqrt(np.mean(a[max(0, pos - 640) : pos + 1280] ** 2)))
        voice = not self.gate or energy > 0.003
        self.mix = min(1.0, self.mix + 0.64) if voice else max(0.0, self.mix - 0.34)
        guide = None
        mix = self.mix
        if guide_row is not None:
            from articulation import adjustment

            idx = self.actor.id
            mix, guide, self.last_silence = adjustment(
                guide_row,
                idx,
                self.last_silence,
                self.model.rest[idx],
                self.last_close,
                next_row,
                self.model.positions,
            )
            self.last_close = guide_row[1]
        if getattr(self.model, "graph", None) is not None:
            patch = self.model.fast_patch(a, self.lag, self.actor.id, mix, guide)
        else:
            y = self.model.estimate(a, self.lag)
            y = y * mix + (
                self.rest * (1.0 - mix)
                if guide is None
                else torch.from_numpy(guide).cuda()
            )
            patch = self.model.image(y[None], self.actor.id, 1.9)[0]
        if self.actor.textures is not None:
            patch = self.actor.textures.match(
                patch.astype(np.float32), guide_row, energy, self.texture_history
            )
        out = self.actor.paste(
            self.base[self.i % len(self.base)], patch, self.jaw_history
        )
        self.i += 1
        return out


def encode(im, quality=89, small=False):
    if small:
        im = cv2.resize(im, (512, 896), interpolation=cv2.INTER_AREA)
    ok, arr = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return arr.tobytes()


def warm(m, actor, delay=6, steps=4, small=False):
    live = Live(m, actor, delay)
    for i in range(delay - 1 + steps):
        frame = live.push(np.zeros(FRAME, dtype=np.float32))
        if frame is not None:
            encode(frame, small=small)
    torch.cuda.synchronize()
