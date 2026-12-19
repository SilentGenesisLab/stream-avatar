"""Run a single local training subprocess. Requests never supply output paths."""

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from profiles import DATA, check_name

LIMIT = 512 * 1024 * 1024
state = {"running": False}


def launch(stream, headers, path, lock):
    global state
    try:
        args = parse_qs(urlsplit(path).query)
        name = check_name(args["name"][0])
        preset = args["preset"][0]
        if preset not in ("standard", "quick"):
            raise ValueError("训练配置无效")
        if headers.get("X-Avatar-Consent") != "yes":
            raise ValueError("请确认你有权使用素材")
        n = int(headers.get("Content-Length", 0))
        if not 1 <= n <= LIMIT:
            raise ValueError("文件为空或超过 512 MB")
    except (KeyError, ValueError) as e:
        return 400, dict(error=str(e))
    if not lock.acquire(blocking=False):
        return 409, dict(error="本机正在试播、预热或训练，请稍后重试")
    tmp = None
    try:
        DATA.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=DATA, prefix=".upload-")
        clip = Path(tmp.name) / "source.mp4"
        state = dict(running=True, stage="正在接收视频", percent=0)
        with clip.open("wb") as f:
            while n:
                buf = stream.read(min(n, 1024 * 1024))
                if not buf:
                    raise ValueError("上传中断")
                f.write(buf)
                n -= len(buf)
        threading.Thread(
            target=worker, args=(clip, name, preset, tmp, lock), daemon=False
        ).start()
        return 202, state
    except Exception:
        state = dict(running=False, error="接收文件失败")
        lock.release()
        if tmp:
            tmp.cleanup()
        return 400, state


def worker(clip, name, preset, tmp, lock):
    global state
    result = {"error": "训练进程提前退出，请检查本机运行环境和显存。"}
    try:
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("train.py")),
            str(clip),
            "--name=" + name,
            "--preset",
            preset,
        ]
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc:
            for line in proc.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if "profile" in event or "error" in event:
                    result = event
                else:
                    state = dict(running=True, **event)
            if proc.wait() and "profile" in result:
                result = {"error": "训练异常退出"}
    except Exception as e:
        result = {"error": str(e)[:240]}
    finally:
        try:
            tmp.cleanup()
        finally:
            state = dict(running=False, **result)
            lock.release()
