"""Fetch external model files into the ignored data directory. No tokens required."""

import argparse
import hashlib
from pathlib import Path

import requests
from profiles import MODELS


def fetch(path, url, digest):
    path.parent.mkdir(parents=True, exist_ok=True)

    def valid(f):
        with f.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == digest

    if path.is_file() and valid(path):
        return path
    part = path.with_name(path.name + ".part")
    print("Downloading", path.name, flush=True)
    with requests.get(url, stream=True, timeout=(20, 150)) as r:
        r.raise_for_status()
        with part.open("wb") as out:
            for block in r.iter_content(1024 * 1024):
                out.write(block)
    if not valid(part):
        raise ValueError("SHA-256 mismatch: " + path.name)
    part.replace(path)
    return path


def core():
    fetch(
        MODELS / "face.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    )
    root = "https://huggingface.co/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/"
    for name, digest in [
        (
            "config.json",
            "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98",
        ),
        (
            "preprocessor_config.json",
            "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
        ),
        (
            "model.safetensors",
            "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
        ),
    ]:
        fetch(MODELS / "whisper" / name, root + name, digest)


def chat():
    name = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    fetch(
        MODELS / "engine" / name,
        "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/"
        + name,
        "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
    )


def voices():
    import onnx
    from piper_tts.patch_voice_with_alignment import add_alignment_output
    from piper_tts.split_voice_for_streaming import split_model

    base = "https://huggingface.co/rhasspy/piper-voices/resolve/c6f97394e50f7b497d4c739188a49a0f1b532767/"
    folder = MODELS / "voices"
    folder.mkdir(exist_ok=True, parents=True)
    for lang, rel, modelhash, cfg in [
        (
            "zh",
            "zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx",
            "9929917bf8cabb26fd528ea44d3a6699c11e87317a14765312420be230be0f3d",
            "d521dc45504a8ccc99e325822b35946dd701840bfb07e3dbb31a40929ed6a82b",
        ),
        (
            "es",
            "es/es_MX/ald/medium/es_MX-ald-medium.onnx",
            "6ca4b9bc22b3fa19792c212822186fa0f34cb73c1bdced6be83e4038aa946e10",
            "94bd0137c7736b2b13ec5c04943e4a0a121b2793ad4bf20c64d625365839edc9",
        ),
    ]:
        src = fetch(MODELS / "cache" / Path(rel).name, base + rel, modelhash)
        fetch(folder / (lang + ".json"), base + rel + ".json", cfg)
        enc, dec = split_model(onnx.load(src))
        if len(enc.graph.output) == 1:
            add_alignment_output(enc)
        for key, m in [("encoder", enc), ("decoder", dec)]:
            onnx.save(m, folder / (lang + "." + key + ".onnx"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("groups", nargs="+", choices=["core", "voices", "chat"])
    for key in ap.parse_args().groups:
        {"core": core, "voices": voices, "chat": chat}[key]()
        print("Ready:", key)
