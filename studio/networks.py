"""Mouth autoencoder, compact temporal regression and local Whisper features."""

import os

import torch
from profiles import MODELS
from torch import nn
from transformers import WhisperFeatureExtractor, WhisperModel

torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True


def conv(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 4, stride=2, padding=1), nn.BatchNorm2d(b), nn.SiLU()
    )


def deconv(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b * 4, 3, padding=1),
        nn.PixelShuffle(2),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class AE(nn.Module):
    def __init__(self, identities=1):
        super().__init__()
        self.encode = nn.Sequential(
            conv(3, 24),
            conv(24, 48),
            conv(48, 64),
            conv(64, 96),
            nn.Flatten(),
            nn.Linear(96 * 6 * 10, 32),
            nn.BatchNorm1d(32),
        )
        self.idcode = nn.Embedding(identities, 16)
        self.decode = nn.Sequential(
            nn.Linear(48, 96 * 6 * 10),
            nn.Unflatten(1, (96, 6, 10)),
            deconv(96, 64),
            deconv(64, 48),
            deconv(48, 32),
            deconv(32, 16),
            nn.Conv2d(16, 3, 3, padding=1),
        )

    def render(self, z, k):
        return self.decode(torch.cat([z, self.idcode(k)], 1))


class Student(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.20),
            nn.Conv1d(ch, 224, 1),
            nn.BatchNorm1d(224),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Conv1d(224, 192, 5, padding=2),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Conv1d(192, 160, 3, padding=1),
            nn.BatchNorm1d(160),
            nn.SiLU(),
            nn.Conv1d(160, 32, 1),
        )

    def forward(self, h):
        return self.net(h.T[None])[0].T


class Front:
    def __init__(self):
        loc = os.environ.get("WHISPER_TINY", str(MODELS / "whisper"))
        self.pre = WhisperFeatureExtractor.from_pretrained(loc)
        self.enc = WhisperModel.from_pretrained(loc).encoder.eval().half().cuda()

    @torch.inference_mode()
    def __call__(self, a):
        w = torch.cat(
            [
                self.pre(
                    a[i : i + 480000], sampling_rate=16000, return_tensors="pt"
                ).input_features
                for i in range(0, len(a), 480000)
            ]
        )
        out = self.enc(w.half().cuda(), output_hidden_states=True).hidden_states
        h = torch.stack(out, dim=2).reshape(-1, len(out), 384)[: len(a) // 320].float()
        h = h - h.mean(0, keepdim=True)
        return (
            h[: len(h) // 2 * 2].reshape(-1, 2, len(out), 384).mean(1)[:, [2, 3, 1, 4]]
        )
