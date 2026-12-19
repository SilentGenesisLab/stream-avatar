"""A new chat takes over the local presenter. Queues and cancellation are per turn."""

import json
import re
import socket
import threading
from collections import OrderedDict
from queue import Empty, Full, Queue

from local_llm import Cancelled, llm, prompt
from playback import Source, clock, packet, talk
from websockets.exceptions import ConnectionClosed

guard = threading.Lock()
active = None
serials = OrderedDict()


def validate(cfg):
    text = cfg.get("text")
    history = cfg.get("history", [])
    if not (
        isinstance(text, str)
        and 0 < len(text.strip()) <= 1000
        and cfg.get("voice") in ("zh", "es")
        and 0.7 <= float(cfg.get("speed", 1)) <= 1.4
    ):
        raise ValueError()
    if not (
        re.fullmatch("[A-Za-z0-9-]{6,64}", cfg.get("client", ""))
        and type(cfg.get("turn")) is int
        and cfg["turn"] > 0
    ):
        raise ValueError()
    if (
        not isinstance(history, list)
        or len(history) > 5
        or any(
            not isinstance(row, list)
            or len(row) != 2
            or not all(isinstance(s, str) for s in row)
            for row in history
        )
    ):
        raise ValueError()
    if type(cfg.get("phase", 0)) is not int or not 0 <= cfg.get("phase", 0) <= 100000:
        raise ValueError()
    cfg.update(export=False, text=text.strip())


class Turn:
    def __init__(self, ws, cfg):
        self.ws = ws
        self.cancelled = threading.Event()
        self.order = cfg["turn"]
        self.client = cfg["client"]
        self.acks = Queue(32)
        self.generation = None

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled

    def cancel(self):
        self.cancelled.set()
        # Interrupt a blocking read and let llama.cpp release the current inference slot.
        s = self.generation
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def read(self):
        try:
            for item in self.ws:
                if item == "cancel":
                    break
                if item != "played" and not (
                    isinstance(item, bytes) and len(item) == 4
                ):
                    break
                self.acks.put_nowait(item)
                if item == "played":
                    return
        except (Full, ConnectionClosed):
            pass
        self.cancel()

    def send(self, data):
        self.check()
        if isinstance(data, str):
            v = json.loads(data)
            v["turn"] = self.order
            data = json.dumps(v, ensure_ascii=False)
        self.ws.send(data)

    def recv(self, timeout):
        until = clock() + timeout
        while clock() < until:
            self.check()
            try:
                return self.acks.get(timeout=0.04)
            except Empty:
                pass
        raise TimeoutError


def split(buf, zh, first, final=False):
    """Emit complete phrases as tokens arrive. Preserve decimals and reader-friendly breaks."""
    soft = (7 if first else 12) if zh else (15 if first else 28)
    cap = (20 if first else 36) if zh else (54 if first else 94)
    i = 0
    cut = 0
    chunks = []
    while i < len(buf):
        ch = buf[i]
        n = i + 1
        if ch in ".，," and i and buf[i - 1].isdigit():
            if n == len(buf) and not final:
                break
            if n < len(buf) and buf[n].isdigit():
                i += 1
                continue
        if ch.isspace():
            cut = n
        if ch in "。！？!?.；;\n" or (ch in "，,：:、" and n >= soft) or n >= cap:
            if n >= cap and not zh and cut > soft:
                n = cut
            while n < len(buf) and buf[n] in "。？！!?….,， ”’」":
                n += 1
            pieces = buf[:n].strip()
            buf = buf[n:]
            i = cut = 0
            if any(x.isalnum() for x in pieces):
                chunks.append(pieces)
            continue
        i += 1
    if final and buf.strip():
        if any(c.isalnum() for c in buf):
            chunks.append(buf.strip())
        buf = ""
    return chunks, buf


class ChatSource(Source):
    def __init__(self, turn, cfg):
        self.turn = turn
        self.lines = Queue(32)
        self.done = threading.Event()
        super().__init__(cfg)
        threading.Thread(target=self.generate, daemon=True).start()

    def write(self, value):
        while not self.close.is_set():
            self.turn.check()
            try:
                self.lines.put(value, timeout=0.04)
                return
            except Full:
                pass

    def generate(self):
        try:
            buf = ""
            n = 0
            size = 0
            zh = self.options["voice"] == "zh"
            for part in llm.tokens(self.turn, prompt(self.options)):
                if self.close.is_set():
                    return
                self.turn.check()
                part = part.replace("*", "").replace(chr(96), "").replace("#", "")
                if not part:
                    continue
                packet(self.turn, "delta", text=part)
                buf += part
                size += len(part)
                spans, buf = split(buf, zh, n == 0)
                for line in spans:
                    self.write(line)
                    n += 1
                if size >= 900:
                    break
            for line in split(buf, zh, n == 0, True)[0]:
                self.write(line)
                n += 1
            if not n:
                raise ValueError("no spoken text")
            packet(self.turn, "text_end", segments=n)
            self.write(None)
        except (Cancelled, ConnectionClosed):
            self.turn.cancel()
        except Exception as e:
            if not self.turn.cancelled.is_set():
                self.write(e)
        finally:
            self.done.set()

    def sentences(self):
        i = 0
        while not self.close.is_set():
            self.turn.check()
            try:
                x = self.lines.get(timeout=0.05)
            except Empty:
                continue
            if x is None:
                return
            if isinstance(x, Exception):
                raise x
            i += 1
            packet(self.turn, "segment", index=i)
            yield x

    def produce(self):
        try:
            from speech import voice

            v = voice(self.options["voice"])
            for pcm in v.frames(
                self.sentences(), self.options["speed"], self.turn.cancelled
            ):
                self.turn.check()
                if self.close.is_set():
                    return
                if self.first is None:
                    self.first = round((clock() - self.start) * 1000)
                self.put(pcm)
            self.total = round((clock() - self.start) * 1000)
            self.put(None)
        except Exception as e:
            self.put(e)

    def __iter__(self):
        while True:
            self.turn.check()
            try:
                x = self.q.get(timeout=0.04)
            except Empty:
                continue
            if x is None:
                return
            if isinstance(x, Exception):
                raise x
            yield x

    def stop(self):
        self.close.set()
        self.worker.join(timeout=0.05)


def run(ws, cfg, prepare, gpu_lock):
    global active
    validate(cfg)
    t = Turn(ws, cfg)
    with guard:
        if t.order <= serials.get(t.client, 0):
            raise ValueError("stale turn")
        serials[t.client] = t.order
        serials.move_to_end(t.client)
        if len(serials) > 96:
            serials.popitem(last=False)
        prev = active
        active = t
        if prev is not None:
            prev.cancel()
    if prev is not None:
        threading.Thread(
            target=prev.ws.close, args=(1000, "已切换到新消息"), daemon=True
        ).start()
    threading.Thread(target=t.read, daemon=True).start()
    acquired = False
    src = None
    try:
        t.check()
        packet(t, "accepted")
        src = ChatSource(t, cfg)
        deadline = clock() + 45
        while not acquired:
            t.check()
            if clock() > deadline:
                raise TimeoutError()
            acquired = gpu_lock.acquire(timeout=0.04)
        t.check()

        def load():
            t.check()
            engine, gpu = prepare()
            t.check()
            # Idle and talk share the same 25 fps forward/reverse body sequence.
            if cfg.get("phase", 0):
                import numpy as np

                engine.base = np.roll(engine.base, -cfg["phase"])
            return engine, gpu

        talk(t, cfg, load, source=src)
    except (Cancelled, ConnectionClosed):
        pass
    except Exception as e:
        if not t.cancelled.is_set():
            print("Chat failure", type(e).__name__, flush=True)
            try:
                packet(t, "error", message="本机回复或语音生成失败，请重试。")
            except (Cancelled, ConnectionClosed):
                pass
    finally:
        t.cancel()
        if acquired:
            gpu_lock.release()
        if src is not None:
            src.stop()
        with guard:
            if active is t:
                active = None
