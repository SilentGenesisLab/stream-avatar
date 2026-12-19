"""Single jaw compositor for calibrated actors. Coordinates are eye-normalized."""

import cv2
import numpy as np
from geometry import L

LOWER = [0, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10]
RIM = np.float32([[-62, -35], [222, -35], [-62, 248], [222, 248]])


def ramp(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def profile(poly, idx, x):
    c = poly[idx]
    return np.interp(x, c[:, 0], c[:, 1]).astype("float32")


class Face:
    def __init__(self, k, maps, pts, shape):
        self.W = np.load(k.file("contour.npy"), allow_pickle=False)
        self.geom = []
        local = pts @ maps[:, :, :2].transpose(0, 2, 1) + maps[:, :, 2][:, None]
        low = local[:, 17, 1]
        chin = local[:, 152, 1]
        # Estimate the displacement ratio once per actor. Retain the residual pose of the real head.
        self.slope = float(np.clip(np.polyfit(low, chin, 1)[0], 0.57, 0.80))
        from scipy.ndimage import gaussian_filter1d

        self.rest = gaussian_filter1d(chin - self.slope * low, 2.4)
        self.nominal = float(np.median(low))
        for m, p in zip(maps, local):
            inv = cv2.invertAffineTransform(m)
            corners = RIM @ inv[:, :2].T + inv[:, 2]
            x, y = np.maximum(0, np.floor(corners.min(0)).astype(int))
            u, v = np.minimum(
                np.int32(shape[1::-1]), np.ceil(corners.max(0)).astype(int)
            )
            h, w = v - y, u - x
            inv[:, 2] -= [x, y]
            m0 = m.copy()
            m0[:, 2] += m[:, :2] @ np.float32([x, y])
            # Sample the displacement on a coarse lattice; remap the RGB image only once.
            H, W = 64, 72
            gy, gx = np.ogrid[:H, :W]
            xx = (gx + 0.5) * (w / W) - 0.5
            yy = (gy + 0.5) * (h / H) - 0.5
            X = np.float32(m0[0, 0] * xx + m0[0, 1] * yy + m0[0, 2])
            Y = np.float32(m0[1, 0] * xx + m0[1, 1] * yy + m0[1, 2])
            self.geom.append((x, y, u, v, inv, X, Y, p[L[:20]], p[152, 1]))

    def contour(self, patch):
        thumb = cv2.resize(patch[8:88, 8:152], (18, 10), interpolation=cv2.INTER_AREA)
        z = np.empty(541, np.float32)
        z[-1] = 1.0
        z[:-1] = thumb.ravel() * (1.0 / 128.0)
        return (z @ self.W).reshape(20, 2)

    def tip(self, lip):
        return 0.66 * lip[15, 1] + 0.34 * lip[14:17, 1].mean()

    def target(self, i, lip, previous=None):
        # Leave the lip timing untouched. Suppress rapid jaw reversals and
        # separate the actor's head pose from the speech already in the source.
        tip = self.tip(lip)
        smooth = tip if previous is None else 0.62 * tip + 0.38 * previous
        return self.rest[i] + self.slope * (
            self.nominal + 0.81 * (smooth - self.nominal)
        )

    def flow(self, X, Y, old, lip, chin, desired):
        # Inverse mapping from new lip corners to the existing actor's lip corners.
        left, right = lip[0, 0], lip[10, 0]
        t = np.clip((X - left) / max(35.0, right - left), 0.0, 1.0)
        dx = (old[0, 0] - left) * (1.0 - t) + (old[10, 0] - right) * t
        bot = profile(lip, LOWER, X)
        top = profile(lip, slice(0, 11), X)
        db = profile(old, LOWER, X + dx) - bot
        dt = profile(old, slice(0, 11), X + dx) - top
        fall = np.maximum(left - X, X - right)
        side = 1.0 - ramp((fall - 2.0) / 40.0)
        mix = ramp((Y - top) / np.maximum(9.0, bot - top))
        dy = dt + (db - dt) * mix
        # The chin and its original shadow move together. Ease off into the neck.
        jaw = chin - desired
        depth = ramp((Y - bot - 6.0) / np.maximum(34.0, chin - jaw - bot - 6.0))
        jaw_side = 1.0 - ramp((np.abs(X - 80.0) - 40.0) / 72.0)
        jaw_neck = 1.0 - ramp((Y - (chin - jaw + 6.0)) / 70.0)
        lip_fade = ramp((Y + 17.0) / np.maximum(24.0, top + 17.0))
        dx = dx * side * lip_fade * (1.0 - depth)
        dy = dy * side * lip_fade * (1.0 - depth) + jaw * jaw_side * depth * jaw_neck
        return dx, dy

    def composite(self, im, i, patch, history=None):
        x, y, u, v, M, X, Y, old, chin = self.geom[i]
        h, w = v - y, u - x
        lip = self.contour(patch)
        desired = self.target(i, lip, history[0] if history else None)
        if history is not None:
            history[:] = [self.tip(lip)]
        dx, dy = self.flow(X, Y, old, lip, chin, desired)
        coarse = np.stack(
            [M[0, 0] * dx + M[0, 1] * dy, M[1, 0] * dx + M[1, 1] * dy], -1
        )
        uv = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        uv[:, :, 0] += np.arange(w, dtype="float32")
        uv[:, :, 1] += np.arange(h, dtype="float32")[:, None]
        area = im[y:v, x:u]
        base = cv2.remap(
            area, uv, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        # Compute the cut from the *new* lip. Discard the decoder's chin pixels.
        line = np.rint(lip @ M[:, :2].T + M[:, 2]).astype("int32")
        pad = int(np.ceil(23.0 * np.linalg.norm(M[:, 0])))
        a, b = np.maximum(0, line.min(0) - pad)
        c, d = np.minimum([w, h], line.max(0) + pad + 1)
        mask = np.ones((d - b, c - a), np.uint8)
        cv2.fillPoly(mask, [np.int32(line - [a, b])], 0)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5) / np.linalg.norm(M[:, 0])
        alpha = ramp((15.0 - dist) / 10.0).astype("float32")
        N = M.copy()
        N[:, 2] -= [a, b]
        synth = cv2.warpAffine(
            patch,
            N,
            (c - a, d - b),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        skin = base[b:d, a:c]
        ring = (dist > 9.0) & (dist < 15.0)
        if ring.any():
            delta = skin[ring].mean(0) - synth[ring].mean(0)
            synth += np.clip(delta, -18, 18) * 0.85
        skin[:] = np.clip(skin + alpha[:, :, None] * (synth - skin), 0, 255)
        area[:] = base
