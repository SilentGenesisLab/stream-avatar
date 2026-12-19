import cv2
import numpy as np

cv2.setNumThreads(1)
L = [
    61,
    185,
    40,
    39,
    37,
    0,
    267,
    269,
    270,
    409,
    291,
    375,
    321,
    405,
    314,
    17,
    84,
    181,
    91,
    146,
    78,
    191,
    80,
    81,
    82,
    13,
    312,
    311,
    310,
    415,
    308,
    324,
    318,
    402,
    317,
    14,
    87,
    178,
    88,
    95,
]


def norm(a):
    return np.linalg.norm(a, axis=-1)


def basis(p):
    dif = p[:, 263] - p[:, 33]
    r = norm(dif)
    a = dif / r[:, None]
    return r, np.stack([a, np.stack([-a[:, 1], a[:, 0]], 1)], 1)


def load(file):
    c = cv2.VideoCapture(str(file))
    fps = c.get(5)
    ims = []
    while True:
        ok, i = c.read()
        if not ok:
            break
        ims.append(i)
    c.release()
    return ims, fps


def source_ids(n, p):
    base = round(len(p) * 25 / 24)
    j = np.arange(n) % (2 * base)
    return np.minimum(
        len(p) - 1, np.rint(np.minimum(j, 2 * base - 1 - j) * 24 / 25).astype(int)
    )


def maps(p):
    r, R = basis(p)
    c = p[:, 2] + r[:, None] * (0.32 * R[:, 1] + 0.01 * R[:, 0])
    m = R * (160 / r[:, None, None])
    return np.concatenate(
        [m, (np.float32([80, 48]) - (m @ c[:, :, None])[:, :, 0])[:, :, None]], 2
    )
