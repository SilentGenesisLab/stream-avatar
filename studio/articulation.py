"""Sample-accurate guides for Piper. Segment durations and audio share one encoder pass."""

from bisect import bisect_left

import numpy as np

RATE = 22050
FRAME = 882
# Empirical visual priors, indices in positions.npy.
GROUPS = [
    "",
    "szʃʂɕʐʒʑθʧʦ",
    "iɪjɨ",
    "eɛæɚ",
    "əʌɐɤ",
    "aɑɒ",
    "uyʊʏwɥ",
    "oɔøœ",
    "fvɸβ",
    "ntdlŋɲkrɡgʈɹχxhɾ",
]
CLASS = {p: i for i, letters in enumerate(GROUPS) for p in letters}


class Utterance:
    def __init__(self, voice, ids, config, duration, offset, span, speed):
        # The pad ID has duration too. Never re-encode or infer timing from character count.
        labels = {v[0]: k for k, v in config.phoneme_id_map.items() if len(v) == 1}
        w = np.rint(duration.reshape(-1)).astype("int64")
        if len(w) != len(ids) or w.sum() * 256 != span:
            raise ValueError("alignment length mismatch")
        labels = [labels.get(int(k), "") for k in ids]
        start = (np.cumsum(w) - w) * 256
        self.tail = offset + span
        self.first = offset
        self.events = []
        self.contacts = []
        self.sounds = []
        shift = (0.072 if voice == "zh" else 0.044) / speed**0.58
        base = offset / RATE
        for idx, key in enumerate(labels):
            if key not in CLASS and key not in ("p", "m", "b"):
                continue
            if key == "ɜ" and voice == "zh":
                continue
            left = start[idx] / RATE
            stop = (start[idx] + 256 * w[idx]) / RATE
            if idx + 1 < len(w) and labels[idx + 1] == "_":
                stop += 256 * w[idx + 1] / RATE
            anchor = base + 0.5 * (left + stop) - shift
            if key in "pmb":
                # The acoustic burst comes after lip contact. Refine this prior in the generated audio.
                center = base + left + min((stop - left) * 0.48, 0.029) - shift
                self.contacts.append(
                    [
                        key,
                        max(base, center),
                        min(0.055, max(0.026, (stop - left) * 0.42)),
                        False,
                    ]
                )
                self.sounds.append((key, anchor))
                continue
            group = CLASS[key]
            if (
                key == "i"
                and voice == "zh"
                and any(x in ("̪", ".") for x in labels[idx + 1 : idx + 4])
            ):
                group = 1
            if (
                voice == "zh"
                and key == "u"
                and self.sounds
                and self.sounds[-1][0] in "ɑao"
                and anchor - self.sounds[-1][1] < 0.065
            ):
                continue
            if key == "h" and self.sounds and self.sounds[-1][0] == "p":
                continue
            self.sounds.append((key, anchor))
            weight = [0, 0.94, 1.04, 1, 1, 1.12, 1.23, 1.21, 0.94, 0.51][group]
            self.events.append(
                (anchor, group, weight, min(0.065, max(0.036, (stop - left) * 0.48)))
            )
        self.times = [e[0] for e in self.events]

    def guide(self, index, buf, origin):
        t = (index + 0.5) * 0.04
        # Fine adjustment by local closure minima. For nasal sounds, prefer low high-band energy.
        contact = 0.0
        for mark in self.contacts:
            key, c, r, done = mark
            if not done and t > c - 0.12:
                vals = []
                for ms in range(-50, 56, 5):
                    q = c + ms * 0.001
                    j = round(q * RATE) - origin
                    if q < self.first / RATE or j < 0 or j + 243 > len(buf):
                        continue
                    a = buf[max(0, j - 243) : j + 243]
                    if len(a) < 220:
                        continue
                    hi = np.sqrt((np.diff(a) ** 2).mean())
                    power = np.sqrt((a * a).mean())
                    score = (
                        np.log(0.002 + hi + 0.12 * power)
                        if key == "m"
                        else np.log(0.005 + power + 0.3 * hi)
                    )
                    vals.append((score + (ms / 41) ** 2, q))
                if vals:
                    c = min(vals)[1]
                    mark[1] = c
                mark[3] = True
            distance = abs(t - c + (0.005 if key == "m" else 0.009))
            plateau = max(r, 0.029) if key == "m" else max(0.023, r * 0.72)
            f = np.clip((distance - plateau) / 0.062, 0, 1)
            contact = max(contact, float(1 - f * f * (3 - 2 * f)))
        weight = np.zeros(10, np.float32)
        j = bisect_left(self.times, t)
        for pos, group, bias, sigma in self.events[max(0, j - 6) : j + 6]:
            weight[group] += bias * np.exp(-0.5 * ((t - pos) / sigma) ** 2)
        weight[9] += 0.045
        weight /= weight.sum()
        return weight, contact


class Planner:
    def __init__(self, voice, rate):
        self.voice = voice
        self.rate = rate
        self.plan = None
        self.sent = 0
        self.offset = 0
        self.audio = np.empty(0, np.float32)
        self.origin = 0

    def begin(self, ids, config, durations, span):
        self.plan = Utterance(
            self.voice, ids, config, durations, self.offset, span, self.rate
        )

    def accept(self, raw, flush=False):
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        self.audio = np.concatenate([self.audio, x])
        self.offset += len(x)
        # Look ahead for a local energy minimum while the next audio block decodes.
        while (self.sent + 1) * FRAME + (0 if flush else 3000) <= self.offset:
            lo = self.sent * FRAME - self.origin
            arr = self.audio[lo : lo + FRAME]
            w, closed = self.plan.guide(self.sent, self.audio, self.origin)
            energy = float(np.sqrt(np.mean(arr**2)))
            hi = float(np.sqrt(np.mean(np.diff(arr) ** 2)))
            row = (w, closed, energy, hi)
            self.sent += 1
            yield np.rint(arr * 32768).astype("<i2").tobytes(), row
        cut = max(0, self.sent * FRAME - self.origin - 6000)
        self.origin += cut
        self.audio = self.audio[cut:].copy()


def adjustment(row, actor, prev, rest, last_close, next_row, positions):
    """Blend in normalized motion space. Smooth transitions without delaying the peak."""
    w, closed, energy, hi = row
    silence = float(np.clip((0.0075 - energy) / 0.006, 0, 1))
    if energy < 0.004 and hi > 0.003:
        silence *= 0.6
    # Reuse the next 40-ms packet already in the audio lookahead. No future packets on EOF.
    middle = closed**2.45
    left = middle if last_close is None else last_close**2.45
    right = middle if next_row is None else next_row[1] ** 2.45
    smooth = 0.18 * (1.0 - 0.82 * middle)
    contact = 0.79 * (middle + smooth * (left + right - 2.0 * middle))
    contact = max(contact, (0.68 * silence + 0.32 * prev) ** 1.6)
    # Actor-specific neutral at natural mouth width + lip compression from the reference.
    basis = positions[actor]
    lip = 0.26 * basis[0] + 0.74 * (1.9 * rest)
    priority = 0.075 + 0.135 * (w[6] + w[7]) + 0.10 * w[1]
    if len(positions) == 1:
        priority = 0.66  # give actor-specific poses more weight on new voices
        contact = max(contact, closed**1.5)
    target = (w @ basis) * priority * (1.0 - contact) + lip * contact
    residual = 0.92 * (1.0 - priority) * (1.0 - contact)
    return residual, target / 1.9, silence
