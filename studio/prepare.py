"""Prepare synchronized training pairs and the short reusable body loop."""

import subprocess

import cv2
import numpy as np
from geometry import L, maps
from profiles import MODELS
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def ffmpeg(*args):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)],
        capture_output=True,
        timeout=240,
    )
    if result.returncode:
        raise ValueError(
            "无法读取视频和原声，请检查音轨、编码和文件格式。"
            + result.stderr.decode(errors="replace")[-240:]
        )


def cadence(audio):
    # RMS peaks approximate a speaking rhythm, not a transcript or a voice identity.
    energy = np.sqrt((audio[: len(audio) // 160 * 160].reshape(-1, 160) ** 2).mean(1))
    env = gaussian_filter1d(energy, 3)
    level = np.percentile(env, 92)
    if level < 0.003:
        raise ValueError("原声过小或无语音，请换一段有清晰口播的素材")
    peaks, _ = find_peaks(
        env, height=0.19 * level, prominence=0.12 * level, distance=12
    )
    active = np.flatnonzero(env > 0.12 * level)
    rate = len(peaks) * 100 / max(100, active[-1] - active[0] + 1)
    return round(float(np.clip(1 + (rate - 3.7) * 0.06, 0.88, 1.12)), 2)


def prepare(video, tmp, dst, report, seconds):
    import mediapipe as mp

    norm = tmp / "clean.mp4"
    wav = tmp / "speech.wav"
    ffmpeg(
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        "mov,matroska,webm,avi",
        "-i",
        video,
        "-map",
        "0:v:0",
        "-t",
        seconds,
        "-vf",
        "fps=24,scale=768:1344:force_original_aspect_ratio=decrease,pad=768:1344:(ow-iw)/2:(oh-ih)/2,setsar=1",
        "-an",
        "-map_metadata",
        "-1",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        15,
        norm,
        "-map",
        "0:a:0",
        "-t",
        seconds,
        "-vn",
        "-ac",
        "1",
        "-af",
        "aresample=16000:async=1:first_pts=0",
        "-ar",
        "16000",
        wav,
    )
    audio = wavfile.read(wav)[1].astype("float32") / 32768
    if len(audio) < 16000 * 5:
        raise ValueError("请提供至少 5 秒的单人口播，建议使用 30 到 60 秒的连续素材")
    speed = cadence(audio)
    path = MODELS / "face.task"
    if not path.is_file():
        raise FileNotFoundError("请先准备 MediaPipe face.task")
    vision = mp.tasks.vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=2,
    )
    cap = cv2.VideoCapture(str(norm))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pts = []
    crops = []
    try:
        with vision.FaceLandmarker.create_from_options(opts) as tracker:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                i = len(pts)
                frame = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                )
                faces = tracker.detect_for_video(
                    frame, round(i * 1000 / 24)
                ).face_landmarks
                if len(faces) != 1:
                    raise ValueError(f"{i / 24:.2f} 秒处需要恰好一张清晰正脸")
                p = np.float32([[q.x * 768, q.y * 1344] for q in faces[0]])
                if np.linalg.norm(p[33] - p[263]) < 64:
                    raise ValueError("人物太远，请选择面部近景")
                if not ((p[L + [152]] > 2) & (p[L + [152]] < [766, 1342])).all():
                    raise ValueError("嘴或下巴出画，请更换素材")
                pts.append(p)
                crops.append(
                    cv2.warpAffine(
                        img,
                        maps(p[None])[0],
                        (160, 96),
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                )
                if i % 48 == 0:
                    report(7 + int(21 * i / max(1, total)), "提取面部关键点", i, total)
    finally:
        cap.release()
    if len(pts) < 120:
        raise ValueError("有效画面少于 5 秒")
    p = np.asarray(pts)
    m = maps(p)
    local = p @ m[:, :, :2].transpose(0, 2, 1) + m[:, :, 2][:, None]
    lips = local[:, L[:20]]
    if (np.abs(lips - [80, 48]) > [78, 46]).any(axis=(1, 2)).mean() > 0.05:
        raise ValueError("口部偏离训练区域，请选用正面、无遮挡的近景")
    gap = local[:, 14, 1] - local[:, 13, 1]
    if np.percentile(gap, 95) - np.percentile(gap, 5) < 3:
        raise ValueError("开合幅度不足，请提供有实际说话动作的视频")
    count = min(360, len(pts))
    ffmpeg(
        "-i",
        norm,
        "-frames:v",
        count,
        "-an",
        "-c:v",
        "copy",
        "-movflags",
        "+faststart",
        dst / "body.mp4",
    )
    np.save(dst / "points.npy", p[:count])
    x = (
        np.stack(
            [
                cv2.resize(
                    a[8:88, 8:152], (18, 10), interpolation=cv2.INTER_AREA
                ).ravel()
                for a in crops
            ]
        ).astype("float32")
        / 128
    )
    y = lips.reshape(len(p), 40)
    xc = x - x.mean(0)
    w = np.linalg.solve(xc.T @ xc + 0.66 * np.eye(xc.shape[1]), xc.T @ (y - y.mean(0)))
    np.save(
        dst / "contour.npy", np.vstack([w, y.mean(0) - x.mean(0) @ w]).astype("float32")
    )
    return np.array(crops), audio, local, speed
