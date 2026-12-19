"""Fixed shape graph; explicit masks reproduce short-prefix convolutions."""

import os

import numpy as np
import torch
from streaming import Model
from torch.nn import functional as F


class GraphModel(Model):
    @torch.inference_mode()
    def prepare(self):
        self.graph = None
        self.inputs = torch.zeros(120 * 640 + 36, device="cuda")
        self.inputs[-4:] = torch.tensor([6.0, 6.0, 0.0, 0.0], device="cuda")
        self.rests = torch.from_numpy(self.rest).cuda()
        self.ticks = torch.arange(120, device="cuda")
        self.host = np.zeros(len(self.inputs), dtype="float32")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(7):
                self.predict_fixed()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            self.out = self.predict_fixed()
        self.graph = g
        torch.cuda.synchronize()

    def predict_fixed(self):
        src = self.inputs
        n = src[-4]
        lag = src[-3]
        who = src[-2].long().view(1)
        mix = src[-1]
        s = F.pad(src[:-36], (0, 480))
        sp = torch.stft(s, 400, 160, window=self.window, return_complex=True)[:, :482]
        mel = (self.fb @ sp.abs().square()).clamp_min_(1e-10).log10_()
        mel = F.pad(mel, (0, 3000 - mel.shape[-1]), value=-10)
        mel = (torch.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0
        enc = self.front.enc
        v = (
            F.gelu(enc.conv2(F.gelu(enc.conv1(mel[None].half())))).transpose(1, 2)
            + enc.embed_positions.weight
        )
        layers = [v]
        for block in enc.layers:
            h = block.self_attn_layer_norm(v)
            v = (
                v
                + block.self_attn(
                    hidden_states=h,
                    attention_mask=None,
                    layer_head_mask=None,
                    output_attentions=False,
                )[0]
            )
            v = v + block.fc2(block.activation_fn(block.fc1(block.final_layer_norm(v))))
            layers.append(v.clamp(-64500, 64500))
            v = layers[-1]
        layers[-1] = enc.layer_norm(v)
        h = (
            torch.stack([layers[j][0, :240] for j in (2, 3, 1, 4)], dim=1)
            .float()
            .view(120, 2, 4, 384)
            .mean(1)
        )
        mask = (self.ticks < n).float()
        h = h - (h * mask[:, None, None]).sum(0, keepdim=True) / n
        z = []
        for m, r in self.bag:
            x = h[:, : r["k"], :].flatten(1)
            x = (((x - r["mu"]) / r["sd"]).clamp(-5, 5)).T[None]
            for idx, layer in enumerate(m.net):
                x = layer(x)
                if idx in (3, 7, 11):
                    x = x * mask
            z.append((x[0] * (self.ticks == n - lag).float()).sum(-1))
        y = torch.stack(z).mean(0) * mix + src[-36:-4]
        z = self.params["offset"].index_select(0, who) + (y * 1.9).clamp(
            -2.65, 2.65
        ) * self.params["scale"].index_select(0, who)
        im = self.ae.render(z.half(), who)
        return (
            (im * 127.5 + 127.5).clamp(0, 255).byte()[0].permute(1, 2, 0).contiguous()
        )

    @torch.inference_mode()
    def fast_patch(self, a, lag, actor, mix, guide=None):
        self.host[: len(a)] = a
        self.host[len(a) : -36] = 0.0
        self.host[-36:-4] = self.rest[actor] * (1 - mix) if guide is None else guide
        self.host[-4:] = (len(a) // 640, lag, actor, mix)
        self.inputs.copy_(torch.from_numpy(self.host))
        self.graph.replay()
        return self.out.cpu().numpy()


def configured(profile):
    import traceback

    m = GraphModel(profile)
    if os.getenv("AVATAR_CUDA_GRAPH", "1") != "0":
        try:
            m.prepare()
            print("GPU graph ready", flush=True)
        except Exception:
            traceback.print_exc()
            m.graph = None
    return m
