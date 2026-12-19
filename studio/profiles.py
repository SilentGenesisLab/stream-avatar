"""Local-only avatar registry. Only completed directories become visible."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("AVATAR_DATA", ROOT / "data")).resolve()
MODELS = DATA / "models"
ACTORS = DATA / "actors"


def check_name(raw):
    name = raw.strip()
    if not re.fullmatch(r"[\w .-]{1,32}", name) or not any(c.isalnum() for c in name):
        raise ValueError("名称请用中英文、数字、空格或短横线，最长 32 字")
    return name


@dataclass(frozen=True)
class Profile:
    id: int
    name: str
    root: Path
    slot: int = 0
    speed: float = 1.0
    legacy: bool = False

    def file(self, key):
        if not self.legacy:
            return self.root / key
        tag = self.id
        return self.root / {
            "body.mp4": f"actors/in{tag:02d}.mp4",
            "cover.jpg": f"cover{tag}.jpg",
            "idle.mp4": f"idle{tag}.mp4",
            "points.npy": f"p{tag}.npy",
            "contour.npy": f"contour{tag}.npy",
        }.get(key, key)


def registry():
    out = {}
    old = DATA / "legacy"
    for k, s, label in [
        (7, 1, "07 · 户外"),
        (9, 2, "09 · 客厅"),
        (5, 0, "05 · 办公室"),
    ]:
        p = Profile(k, label, old, s, 1.0, True)
        if p.file("body.mp4").is_file() and p.file("adapt.pt").is_file():
            out[k] = p
    for f in sorted(ACTORS.glob("*/profile.json")):
        if not f.parent.name.isdecimal():
            continue
        try:
            v = json.loads(f.read_text(encoding="utf-8"))
            k = int(f.parent.name)
            if k < 100 or v["version"] != 1 or v["id"] != k:
                continue
            p = Profile(
                k, check_name(v["name"]), f.parent, 0, float(v.get("speed", 1.0))
            )
            if all(
                p.file(key).is_file()
                for key in (
                    "body.mp4",
                    "cover.jpg",
                    "idle.mp4",
                    "points.npy",
                    "fine.pt",
                    "adapt.pt",
                    "rest.npy",
                    "positions.npy",
                    "contour.npy",
                )
            ):
                out[k] = p
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return out
