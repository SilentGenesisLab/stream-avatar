"""Render a short deterministic audio sequence on the local GPU."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "studio"))
from live import prepare_engine
from profiles import registry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", type=int)
    args = p.parse_args()
    profiles = registry()
    if not profiles:
        p.error("Train a profile first")
    actor = args.actor or next(iter(profiles))
    engine, gpu = prepare_engine(actor, 6)
    frames = 0
    for i in range(36):
        phase = (np.arange(640) + i * 640) * 2 * np.pi * 160 / 16000
        samples = (np.sin(phase) * (0.06 if i < 20 else 0)).astype("float32")
        img = engine.push(samples)
        if img is not None:
            assert img.dtype == np.uint8 and img.shape == (1344, 768, 3)
            frames += 1
    assert frames == 31
    print(f"{gpu}: {frames} rendered frames for actor {actor}")


if __name__ == "__main__":
    main()
