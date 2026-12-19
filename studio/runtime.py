"""Load one trained avatar at a time."""

import cv2
import numpy as np
import torch
from geometry import load, maps
from networks import AE, Front, Student


class Fast:
    def __init__(self, profile):
        self.profile = profile
        D = profile.root
        self.front = Front()
        self.ae = AE(3 if profile.legacy else 1).cuda().eval()
        self.ae.load_state_dict(
            torch.load(D / "fine.pt", map_location="cuda", weights_only=True)
        )
        self.ae.half().to(memory_format=torch.channels_last)
        self.params = torch.load(D / "adapt.pt", map_location="cuda", weights_only=True)
        self.bag = []
        for row in self.params["bag"]:
            n = Student(row["k"] * 384).cuda()
            n.load_state_dict(row["state"])
            self.bag.append((n.eval(), row))

    @torch.inference_mode()
    def image(self, y, id, gain=1.9):
        k = id
        z = (
            self.params["offset"][k]
            + (y * gain).clamp(-2.65, 2.65) * self.params["scale"][k]
        )
        out = self.ae.render(z.half(), torch.full((len(y),), k, device="cuda"))
        return (
            (out * 127.5 + 127.5)
            .clamp(0, 255)
            .byte()
            .permute(0, 2, 3, 1)
            .contiguous()
            .cpu()
            .numpy()
        )


class Actor:
    def __init__(self, profile):
        id = profile.slot
        self.id = id
        self.ims, fps = load(profile.file("body.mp4"))
        self.p = np.load(profile.file("points.npy"))
        assert len(self.p) == len(self.ims) and fps == 24
        from detail import TextureBank

        self.textures = None if profile.legacy else TextureBank(self.ims, self.p)
        from jaw import Face

        self.face = Face(profile, maps(self.p), self.p, self.ims[0].shape)
        yy, xx = np.ogrid[:96, :160]
        rad = np.sqrt(((yy - 47.0) / 46) ** 2 + ((xx - 80.0) / 79) ** 2)
        self.inside = np.clip((0.76 - rad) / 0.23, 0, 1)[:, :, None].astype(np.float32)

    def paste(self, i, patch, history=None):
        im = self.ims[i].copy()
        patch = patch.astype(np.float32)
        patch += self.inside * (patch - cv2.GaussianBlur(patch, (0, 0), 1.35)) * 0.34
        self.face.composite(im, i, patch, history)
        cv2.rectangle(im, (12, 14), (269, 47), (20, 26, 25), -1)
        cv2.putText(
            im,
            "AI  /  SYNTHETIC",
            (20, 37),
            cv2.FONT_HERSHEY_DUPLEX,
            0.63,
            (216, 235, 235),
            1,
            cv2.LINE_AA,
        )
        return im
