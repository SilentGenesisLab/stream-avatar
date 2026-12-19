"""Match the learned mouth to the actor's own texture bank.

The decoder supplies shape and appearance. A soft pose prior improves
out-of-sample vowel openings when training footage is very short.
"""

import cv2
import numpy as np
from geometry import maps


def feature(patch):
    return (
        cv2.resize(patch[15:83, 18:142], (20, 10), interpolation=cv2.INTER_AREA)
        .astype("float32")
        .ravel()
        / 55.0
    )


def normalized(x):
    low, high = np.percentile(x, [4, 96])
    return np.clip((x - low) / max(1.0, high - low), 0, 1)


class TextureBank:
    def __init__(self, frames, pts):
        transforms = maps(pts)
        p = pts @ transforms[:, :, :2].transpose(0, 2, 1) + transforms[:, :, 2][:, None]
        self.open = normalized(p[:, 14, 1] - p[:, 13, 1])
        self.width = normalized(np.linalg.norm(p[:, 61] - p[:, 291], axis=-1))
        self.bank = np.stack(
            [
                cv2.warpAffine(img, m, (160, 96), borderMode=cv2.BORDER_REPLICATE)
                for img, m in zip(frames, transforms)
            ]
        )
        self.features = np.stack([feature(patch) for patch in self.bank])
        y, x = np.ogrid[:96, :160]
        self.mask = np.clip(
            (1.2 - ((x - 80.0) / 65.0) ** 2 - ((y - 49.0) / 39.0) ** 2) * 2, 0, 1
        ).astype("float32")[:, :, None]

    def match(self, patch, row, energy, history):
        dist = ((self.features - feature(patch)) ** 2).mean(1)
        level = min(1.0, max(0.0, (energy - 0.003) / 0.081)) ** 0.57
        closed = 1.0 if energy < 0.003 else 0.0
        target = 0.78 * level
        if row is not None:
            w, c, e, _ = row
            closed = max(c, float(e < 0.003))
            vowel = float(
                w @ np.float32([0, 0.2, 0.42, 0.71, 0.52, 1.0, 0.32, 0.72, 0.19, 0.38])
            )
            target = 0.76 * vowel + 0.24 * level
            width = float(
                w
                @ np.float32([0.5, 0.67, 0.89, 0.83, 0.59, 0.68, 0.09, 0.21, 0.5, 0.5])
            )
            dist += 0.22 * (self.width - width) ** 2
        target *= 1.0 - closed
        if history:
            prev, old = history
            if closed < 0.7:
                target = 0.8 * target + 0.2 * old
            dist += 0.048 * ((self.features - self.features[prev]) ** 2).mean(1)
        dist += (2.35 if row is not None else 0.76) * (self.open - target) ** 2
        i = int(dist.argmin())
        history[:] = [i, target]
        return patch + (self.bank[i].astype("float32") - patch) * self.mask * 0.80
