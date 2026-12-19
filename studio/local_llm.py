"""One local llama.cpp process. Speech and model prompts never leave loopback."""

import atexit
import http.client
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from profiles import MODELS

HERE = MODELS / "engine"
WEIGHTS = HERE / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"


def executable():
    return (
        os.environ.get("LLAMA_SERVER")
        or shutil.which("llama-server")
        or str(HERE / ("llama-server.exe" if os.name == "nt" else "llama-server"))
    )


def available():
    return WEIGHTS.is_file() and bool(shutil.which(executable()))


class Cancelled(Exception):
    pass


class LocalModel:
    def __init__(self):
        self.child = None
        self.lock = threading.Lock()
        self.ready = False
        self.key = secrets.token_urlsafe(32)
        self.stop = False

    def start(self):
        with self.lock:
            if self.stop:
                raise Cancelled
            if self.child is not None and self.child.poll() is None:
                return
            self.ready = False
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                self.port = probe.getsockname()[1]
            env = os.environ.copy()
            env["PATH"] = (
                str(Path(sys.executable).parent / "Lib/site-packages/torch/lib")
                + os.pathsep
                + env["PATH"]
            )
            cmd = [
                executable(),
                "-m",
                str(WEIGHTS),
                "--alias",
                "local-chat",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--api-key",
                self.key,
                "--offline",
                "--no-ui",
                "--no-slots",
                "--parallel",
                "1",
                "-c",
                "6144",
                "-ngl",
                "99",
                "--jinja",
                "--log-disable",
            ]
            self.child = subprocess.Popen(
                cmd,
                cwd=HERE,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    def wait(self, abort):
        self.start()
        deadline = time.monotonic() + 65
        while not abort.is_set():
            if self.child.poll() is not None:
                raise RuntimeError("Local generator unavailable")
            if self.ready:
                return
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=0.7)
            try:
                conn.request(
                    "GET", "/health", headers={"Authorization": "Bearer " + self.key}
                )
                if conn.getresponse().status == 200:
                    self.ready = True
                    return
            except OSError:
                pass
            finally:
                conn.close()
            if time.monotonic() > deadline:
                raise TimeoutError
            abort.wait(0.12)
        raise Cancelled

    def close(self):
        with self.lock:
            self.stop = True
            if self.child and self.child.poll() is None:
                self.child.terminate()
                try:
                    self.child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.child.kill()

    def tokens(self, turn, messages):
        self.wait(turn.cancelled)
        body = json.dumps(
            dict(
                model="local-chat",
                messages=messages,
                stream=True,
                temperature=0.63,
                top_p=0.86,
                max_tokens=310,
                repeat_penalty=1.08,
            ),
            ensure_ascii=False,
        ).encode("utf8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=40)
        try:
            conn.connect()
            turn.generation = conn.sock
            turn.check()
            conn.request(
                "POST",
                "/v1/chat/completions",
                body,
                {
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + self.key,
                },
            )
            r = conn.getresponse()
            if r.status != 200:
                raise RuntimeError("Generator status " + str(r.status))
            for raw in r:
                turn.check()
                if not raw.startswith(b"data:"):
                    continue
                chunk = raw[5:].strip()
                if chunk == b"[DONE]":
                    return
                obj = json.loads(chunk)
                if obj.get("error"):
                    raise RuntimeError("Generator error")
                if obj.get("choices"):
                    delta = obj["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
        finally:
            turn.generation = None
            conn.close()


llm = LocalModel()
atexit.register(llm.close)


def prompt(cfg):
    zh = cfg["voice"] == "zh"
    rules = (
        "你是小岚，一个在本地运行、用普通话自然交流的虚拟人。用简体中文直接对话，语气像与朋友当面交谈。第一句简洁自然，尽快回答问题。通常用两到三句话，不超过九十个汉字。每一句都有标点。只给可以朗读的回复，不写动作、表情、标题、括号、网址、列表或 Markdown。不假装看见或听见用户。"
        if zh
        else "Eres Luz, una presentadora virtual que habla español de México. Responde directamente en español mexicano natural en dos o tres frases breves. Empieza con una frase corta. Máximo 65 palabras. Usa puntuación natural. Texto para decir en voz alta, sin listas, emojis, nombres de rol ni formato. No inventes que ves u oyes al usuario."
    )
    messages = [{"role": "system", "content": rules}]
    for q, a in cfg.get("history", [])[-5:]:
        messages.extend(
            [
                {"role": "user", "content": q[:320]},
                {"role": "assistant", "content": a[:420]},
            ]
        )
    messages.append({"role": "user", "content": cfg["text"]})
    return messages
