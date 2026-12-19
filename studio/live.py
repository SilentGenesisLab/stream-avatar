"""Private local avatar bridge. Loopback only. Text exports are written only when requested."""

import argparse
import html
import importlib.util
import json
import os
import re
import struct
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jobs
from local_llm import available, llm
from profiles import DATA, MODELS, registry
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

ROOT = Path(__file__).resolve().parent


os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
host = "127.0.0.1"
lock = threading.Lock()
model = actor = None


def speech_available():
    return bool(os.getenv("AVATAR_TTS_COMMAND")) or (
        importlib.util.find_spec("piper_tts") is not None
        and (MODELS / "voices" / "zh.encoder.onnx").is_file()
    )


def prepare_engine(k, lag):
    global model, actor
    from cuda_graph import configured
    from runtime import Actor
    from streaming import Live, torch, warm

    profile = registry()[k]
    reuse = model is not None and model.profile.id == k and actor is not None
    if not reuse:
        actor = model = None
        torch.cuda.empty_cache()
        model = configured(profile)
        actor = Actor(profile)
    engine = Live(model, actor, lag)
    warm(model, actor, lag, 2 if reuse else 14)
    return engine, torch.cuda.get_device_name()


def warmup():
    first = next(iter(registry()), None)
    if first is None:
        return

    def init_text():
        try:
            llm.wait(threading.Event())
        except Exception as exc:
            print("Text warmup", type(exc).__name__, flush=True)

    if available() and speech_available():
        threading.Thread(target=init_text, daemon=True).start()
    try:
        with lock:
            prepare_engine(first, 6)
            from speech import warm_voice

            if speech_available():
                warm_voice("zh")
        print("Presenter ready", flush=True)
    except Exception as exc:
        print("Presenter warmup", type(exc).__name__, flush=True)


def stream(ws):
    acquired = False
    try:
        cfg = json.loads(ws.recv(timeout=12))
        k = int(cfg["actor"])
        lag = int(cfg["delay"])
        if k not in registry() or lag not in (2, 3, 4, 6, 10):
            ws.close(1008, "配置不支持")
            return
        if ws.request.path in ("/chat", "/talk") and not speech_available():
            ws.close(1013, "请按照 README 配置语音引擎，或使用音频与麦克风")
            return
        if ws.request.path == "/chat" and not available():
            ws.close(1013, "请配置 llama-server 和 Qwen3，或切换到文字口播")
            return
        if jobs.state.get("running"):
            ws.close(1013, "正在训练新人物，请稍后试播")
            return
        if cfg.get("cadence") is True:
            cfg["speed"] = min(
                1.4, max(0.7, float(cfg.get("speed", 1)) * registry()[k].speed)
            )

        def prepare():
            return prepare_engine(k, lag)

        if ws.request.path == "/chat":
            import chat_session

            chat_session.run(ws, cfg, prepare, lock)
            return
        acquired = lock.acquire(timeout=1.0)
        if not acquired:
            ws.close(1013, "人物正在初始化或已有其他试播，请稍后重试")
            return
        if ws.request.path == "/talk":
            from playback import talk

            talk(ws, cfg, prepare)
            return
        ws.send(json.dumps({"state": "loading"}))
        engine, gpu = prepare()
        from streaming import encode, np

        ws.send(json.dumps({"state": "ready", "gpu": gpu}))
        buf = None
        while True:
            part = ws.recv(timeout=12)
            if not isinstance(part, bytes) or len(part) != 640:
                ws.close(1003, "每包需 320 个 16 位采样点")
                return
            if buf is None:
                buf = part
                continue
            t = time.perf_counter()
            samples = np.frombuffer(buf + part, dtype="<i2").astype("float32") / 32768
            buf = None
            im = engine.push(samples)
            if im is not None:
                b = encode(im)
                ws.send(
                    struct.pack("<If", engine.i - 1, (time.perf_counter() - t) * 1000)
                    + b
                )
    except ConnectionClosed:
        pass
    except (TimeoutError, ValueError, KeyError, TypeError):
        ws.close(1008, "会话超时或音频数据异常")
    except Exception:
        traceback.print_exc()
        ws.close(1011, "生成失败，请检查语音模型或程序日志")
    finally:
        if acquired:
            lock.release()


class Files(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def json(self, code, data):
        raw = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.headers.get("Host") != addr or self.headers.get("Origin") != url:
            self.send_error(403)
            return
        if self.path.split("?")[0] == "/api/train":
            self.connection.settimeout(60)
            self.json(*jobs.launch(self.rfile, self.headers, self.path, lock))
            return
        if self.path != "/off":
            self.send_error(404)
            return
        if jobs.state.get("running"):
            self.send_error(409)
            return
        self.send_response(204)
        self.end_headers()
        threading.Thread(target=server.shutdown, daemon=True).start()

    def do_GET(self):
        if self.headers.get("Host") != addr:
            self.send_error(403)
            return
        name = self.path.split("?")[0]
        profiles = registry()
        if name == "/api/training":
            self.json(200, jobs.state)
            return
        if name == "/" and not profiles:
            name = "/train"
        types = {"/": "text/html; charset=UTF-8", "/train": "text/html; charset=UTF-8"}
        for js in ("app", "mic", "train", "voice", "talk", "chat"):
            types["/" + js + ".js"] = "text/javascript; charset=UTF-8"
        for wav in ("cn", "demo"):
            if (DATA / "legacy" / (wav + ".wav")).is_file():
                types["/" + wav + ".wav"] = "audio/wav"
        cover = re.fullmatch(r"/cover([0-9]{1,10})[.]jpg", name)
        idle = re.fullmatch(r"/idle([0-9]{1,10})[.]mp4", name)
        if cover and int(cover[1]) in profiles:
            types[name] = "image/jpeg"
        if idle and int(idle[1]) in profiles:
            f = profiles[int(idle[1])].file("idle.mp4")
            if not f.is_file():
                self.send_error(404)
                return
            size = f.stat().st_size
            start = 0
            end = size - 1
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):
                try:
                    first, last = rng[6:].split("-", 1)
                    start = max(0, int(first)) if first else max(0, size - int(last))
                    end = min(size - 1, int(last)) if first and last else size - 1
                    if not 0 <= start <= end < size:
                        raise ValueError
                except ValueError:
                    self.send_error(416)
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            try:
                with f.open("rb") as buf:
                    buf.seek(start)
                    self.wfile.write(buf.read(end - start + 1))
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if name.startswith("/output/"):
            import shutil

            from playback import outputs

            f = outputs.get(name)
            if not f or not f.is_file():
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(f.stat().st_size))
            self.send_header(
                "Content-Type", "audio/wav" if f.suffix == ".wav" else "video/mp4"
            )
            self.send_header(
                "Content-Disposition", 'attachment; filename="' + f.name + '"'
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                with f.open("rb") as inp:
                    shutil.copyfileobj(inp, self.wfile)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if name not in types:
            self.send_error(404)
            return
        if name == "/":
            options = "".join(
                f'<option data-speed="{p.speed}" value="{p.id}">{html.escape(p.name)}</option>'
                for p in profiles.values()
            )
            page = (
                (ROOT / "studio.html")
                .read_text(encoding="utf8")
                .replace("<!--ACTORS-->", options)
            )
            if "/cn.wav" not in types or "/demo.wav" not in types:
                page = re.sub(
                    r'<button[^>]*data-mode="(?:cn|demo)"[^>]*>.*?</button>', "", page
                )
            mode = (
                "audio"
                if not speech_available()
                else ("chat" if available() else "text")
            )
            raw = page.replace('data-default="chat"', f'data-default="{mode}"').encode()
        elif name == "/train":
            raw = (ROOT / "train.html").read_bytes()
        elif name.endswith(".wav"):
            raw = (DATA / "legacy" / name[1:]).read_bytes()
        elif cover:
            raw = profiles[int(cover[1])].file("cover.jpg").read_bytes()
        else:
            raw = (ROOT / name[1:]).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", types[name])
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "microphone=(self), camera=()")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'unsafe-inline'; img-src 'self' blob:; connect-src 'self' ws://"
            + host
            + ":"
            + str(port + 1)
            + "; media-src 'self' blob:; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    port = args.port
    addr = f"{host}:{port}"
    url = "http://" + addr
    if args.open:
        import http.client

        try:
            h = http.client.HTTPConnection(host, port, timeout=2)
            h.request("GET", "/")
            if "Stream Avatar" in h.getresponse().read().decode("utf-8", "ignore"):
                webbrowser.open(url)
                sys.exit(0)
        except OSError:
            pass
    server = ThreadingHTTPServer((host, port), Files)
    with serve(
        stream,
        host,
        port + 1,
        origins=[url],
        compression=None,
        max_queue=8,
        max_size=32768,
        close_timeout=1,
    ) as ws:
        threading.Thread(target=ws.serve_forever, daemon=True).start()
        threading.Thread(target=warmup, daemon=True).start()
        print("READY", url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            ws.shutdown()
            llm.close()
