"""Train an independent local avatar from one consented talking-head video."""

import argparse
import json
import os
import secrets
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from profiles import ACTORS, Profile, check_name


def report(percent, stage, current=0, total=0):
    print(
        json.dumps(
            dict(percent=percent, stage=stage, current=current, total=total),
            ensure_ascii=False,
        ),
        flush=True,
    )


def appearance(dst, images, steps):
    import torch
    from networks import AE

    x = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
    ae = AE().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(ae.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    y, u = torch.meshgrid(
        torch.linspace(-1, 1, 96, device="cuda"),
        torch.linspace(-1, 1, 160, device="cuda"),
        indexing="ij",
    )
    weight = (0.21 + 1.2 * torch.exp(-3 * y * y - 4 * u * u))[None, None]
    scaler = torch.amp.GradScaler("cuda")
    for i in range(steps):
        ids = torch.randint(len(x), (32,), device="cuda")
        target = x[ids].contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.float16):
            z = ae.encode(target)
            out = ae.render(z + torch.randn_like(z) * 0.045, torch.zeros_like(ids))
            e = out.float() - target
            loss = (weight * e.abs()).mean() + 0.56 * (
                e.diff(dim=2).abs().mean() + e.diff(dim=3).abs().mean()
            )
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if i % 50 == 0:
            if not torch.isfinite(loss):
                raise RuntimeError("外观训练数值异常")
            report(30 + int(36 * i / steps), "训练嘴部外观", i, steps)
    ae.eval()
    with torch.no_grad():
        codes = torch.cat([ae.encode(b) for b in x.split(64)])
        if not torch.isfinite(codes).all():
            raise RuntimeError("无效外观参数")
    torch.save(ae.cpu().state_dict(), dst / "fine.pt")
    return codes


def pose_bank(dst, codes, p):
    """Select mouth prototypes from this actor's own motion, including a resting pose."""
    import numpy as np

    gap = p[:, 14, 1] - p[:, 13, 1]
    width = np.linalg.norm(p[:, 61] - p[:, 291], axis=-1)

    def scale(x):
        a, b = np.percentile(x, [5, 95])
        return np.clip((x - a) / max(1.0, b - a), 0, 1)

    g, w = scale(gap), scale(width)
    anchors = [
        (0, 0.5),
        (0.23, 0.7),
        (0.35, 0.93),
        (0.58, 0.85),
        (0.48, 0.55),
        (0.98, 0.58),
        (0.26, 0.03),
        (0.68, 0.17),
        (0.17, 0.5),
        (0.35, 0.5),
    ]
    bank = []
    for k, (a, b) in enumerate(anchors):
        cost = (g - a) ** 2 + (0.12 if k == 0 else 0.37) * (w - b) ** 2
        if k == 0:
            cost += np.maximum(0, gap - 1.8) * 0.5
        ids = np.argsort(cost)[: min(12, max(3, len(gap) // 36))]
        bank.append(codes[ids].mean(0))
    bank = np.float32(bank)
    np.save(dst / "positions.npy", bank[None])
    np.save(dst / "rest.npy", bank[:1] / 1.9)


def acoustic(dst, codes, audio, p, steps):
    import torch
    from geometry import source_ids
    from networks import Front, Student

    report(67, "提取原声特征")
    front = Front()
    n = min(len(audio) // 640, round(len(p) * 25 / 24))
    idx = source_ids(n, p)
    off = codes.mean(0, keepdim=True)
    scale = codes.std(0, keepdim=True).clamp_min(0.035)
    y = (codes - off) / scale
    pose_bank(dst, y.cpu().numpy(), p)
    # Match the rolling inference window. Include several short prefixes for first syllables.
    spans = [(i, min(i + 120, n)) for i in range(0, n, 60) if n - i >= 40]
    spans += [(0, 24), (0, 50), (max(0, n - 120), n)]
    features = []
    targets = []
    for i, j in spans:
        features.append(front(audio[i * 640 : j * 640]))
        targets.append(y[idx[i:j]])
    h = torch.cat(features).clone()
    target = torch.cat(targets)
    bag = []
    for i, k in enumerate([2, 3, 4, 3]):
        x = h[:, :k].flatten(1)
        mu = x.mean(0)
        sd = x.std(0).clamp_min(0.01)
        x = ((x - mu) / sd).clamp(-5, 5)
        model = Student(x.size(1)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0003)
        for _ in range(steps):
            err = model(x) - target
            loss = err.square().mean() + 0.33 * err.diff(dim=0).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if not torch.isfinite(loss):
            raise RuntimeError("无效声学参数")
        bag.append(
            dict(k=k, mu=mu.cpu(), sd=sd.cpu(), state=model.eval().cpu().state_dict())
        )
        report(70 + 4 * i, "训练声音到口型的映射", i + 1, 4)
    torch.save(dict(bag=bag, offset=off.cpu(), scale=scale.cpu()), dst / "adapt.pt")


def idle(profile):
    import subprocess

    import cv2
    import numpy as np
    import torch
    from geometry import source_ids
    from networks import AE
    from runtime import Actor

    dst = profile.root
    actor = Actor(profile)
    ae = AE().cuda().eval()
    ae.load_state_dict(
        torch.load(dst / "fine.pt", map_location="cuda", weights_only=True)
    )
    params = torch.load(dst / "adapt.pt", map_location="cuda", weights_only=True)
    rest = torch.from_numpy(np.load(dst / "positions.npy")[:, 0]).cuda()
    with torch.inference_mode():
        z = params["offset"] + params["scale"] * rest.clamp(-2.65, 2.65)
        patch = (
            (
                ae.render(z, torch.zeros(1, device="cuda", dtype=torch.long))[0] * 127.5
                + 127.5
            )
            .clamp(0, 255)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
    patch = actor.textures.match(patch, None, 0, [])
    seq = source_ids(2 * round(len(actor.p) * 25 / 24), actor.p)
    hist = []
    with subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "512x896",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-g",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(dst / "idle.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for j, i in enumerate(seq):
            im = actor.paste(i, patch, hist)
            if j == 0:
                (dst / "cover.jpg").write_bytes(cv2.imencode(".jpg", im)[1].tobytes())
            if j % 60 == 0:
                report(84 + int(15 * j / len(seq)), "生成闭嘴待机循环", j, len(seq))
            proc.stdin.write(
                cv2.resize(im, (512, 896), interpolation=cv2.INTER_AREA).tobytes()
            )
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("待机视频编码失败")


def train(video, name, preset="standard", seconds=60):
    start = time.monotonic()
    name = check_name(name)
    if not video.is_file() or not 5 <= seconds <= 90:
        raise ValueError("视频不存在或时长参数超出 5 到 90 秒")
    report(1, "检查本机训练环境")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("需要支持 CUDA 的 PyTorch 和 NVIDIA 显卡")
    from prepare import prepare

    torch.manual_seed(41)
    ACTORS.mkdir(parents=True, exist_ok=True)
    key = 100000 + secrets.randbelow(900000000)
    steps, epochs = {"quick": (550, 140), "standard": (1800, 240)}[preset]
    # Publish by a same-filesystem rename only after the entire avatar is usable.
    with tempfile.TemporaryDirectory(dir=ACTORS, prefix=".training-") as tmp:
        work = Path(tmp)
        dst = work / "result"
        dst.mkdir()
        report(4, "同步视频和原声")
        crops, audio, p, speed = prepare(video.resolve(), work, dst, report, seconds)
        codes = appearance(dst, crops, steps)
        acoustic(dst, codes, audio, p, epochs)
        idle(Profile(key, name, dst))
        info = dict(
            version=1,
            id=key,
            name=name,
            preset=preset,
            frames=len(p),
            seconds=round(len(p) / 24, 2),
            speed=speed,
            steps=steps,
            training_seconds=round(time.monotonic() - start, 2),
        )
        (dst / "profile.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8"
        )
        dst.rename(ACTORS / str(key))
    print(
        json.dumps(dict(percent=100, stage="已完成", profile=info), ensure_ascii=False),
        flush=True,
    )
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--preset", choices=["quick", "standard"], default="standard")
    ap.add_argument("--seconds", type=int, default=60)
    args = ap.parse_args()
    try:
        train(**vars(args))
    except Exception as e:
        print(json.dumps(dict(error=str(e)[:500]), ensure_ascii=False), flush=True)
        raise
