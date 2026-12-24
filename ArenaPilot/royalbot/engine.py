"""Application layer. Observations, predictions and confirmed plays stay separate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from concurrent.futures import ThreadPoolExecutor
import time
import json
from pathlib import Path
import cv2
import numpy as np

from .hand import HandDetector
from .hand_profile import DEFAULT_PROFILE
from .board import BoardDetector
from .hud import HudReader
from .geometry import Layout, point_from_analysis
from .labels import LabelReader
from .effects import rage_circle
from .state import Battle, Unit
from .tactics import Planner, legal_tiles, spell_allowed
from .combat import ROLL, ROLL_MARGIN, stats
from .learning import Match
from .scouting import forecast

DEMO = Path(__file__).with_name("data") / "example.mp4"


@dataclass
class Result:
    image: np.ndarray
    view: np.ndarray
    layout: Layout
    record: dict
    heat: np.ndarray | None
    captured_at: float | None = None


def authorized_action(b, layout, action):
    if b.hud.get("clock_estimated"):
        return False
    if (
        action is None
        or b.locked
        or b.pending
        or not b.clock_ok
        or b.good < 3
        or not layout.panel
        or not layout.aligned
        or layout.is_reference
    ):
        return False
    if b.source not in ("bar", "digit") or b.hud["elixir_confidence"] < 0.73 or b.hud["confidence"] < 0.78:
        return False
    if not b.legal(action.slot) or not (0 <= action.row < 32 and 0 <= action.col < 18):
        return False
    card = b.hand[action.slot]
    return bool(
        card["confidence"] >= 0.75
        and card["name"] == action.name
        and sum(c["name"] != "unknown" for c in b.hand[:4]) >= 3
        and legal_tiles(action.name, b)[action.row, action.col]
        and spell_allowed(b, action)
    )


class Analyzer:
    def __init__(self, profile=DEFAULT_PROFILE, memory=None):
        cv2.setNumThreads(2)
        self.hand = HandDetector(profile=profile)
        self.hud = HudReader()
        self.board = BoardDetector()
        self.labels = LabelReader()
        self.planner = Planner(memory=memory)
        self.match = Match(memory) if memory is not None else None
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vision")
        self.reset()

    def reset(self):
        if self.match:
            self.match.clear()
        self.b = Battle()
        self.layout = None
        self.layout_task = None
        self.last_checked = -100.0
        self.last_dispatch = -100.0
        self.last_fingerprint = None
        self.freeze_time = None
        self.clock_anchor = None
        self.last_ring_scan = -100.0
        self.ring_task = None

    def _clock(self, view, hud, t, speed):
        """Bridge a brief red flash using the last actual reading. No input on an estimate."""
        if hud["clock"] is not None:
            if hud["confidence"] > 0.65 and (not self.clock_anchor or self.clock_anchor[1] != hud["clock"]):
                self.clock_anchor = (t, hud["clock"], hud["overtime"])
            return
        if not self.clock_anchor or not self.b.started or not self.b.valid:
            return
        at, clock, ot = self.clock_anchor
        lag = (t - at) * speed
        if not (0 < lag < 2.1 and 0 < clock <= 32 and not ot):
            return
        roi = view[18:44, 455:535].astype(np.int16)
        red = ((roi[:, :, 2] > 106) & (roi[:, :, 2] - roi[:, :, 1] > 65)).mean()
        if not (0.10 < red < 0.72 and (roi.min(2) > 161).mean() < 0.04):
            return
        if not {"towers", "elixir_drop"}.issubset(hud["evidence"]):
            return
        hud.update(
            clock=max(0, clock - int(lag + 0.29)),
            overtime=False,
            multiplier=2,
            clock_estimated=True,
            confidence=0.70,
        )

    def _units(self, l, img, view):
        # Annotated video has tiny obstructions right on the sprites. Prefer
        # the letter shapes on the arena. Never use the right-hand move log.
        units = []
        if l.is_reference:
            for d in self.labels.detect(view):
                x, y = point_from_analysis(d["x"], d["y"])
                if d["team"] == "unknown" or not (0 <= x < 18 and 0 <= y < 32):
                    continue
                units.append(Unit(d["name"], d["team"], x, y, d["confidence"], d["unit"]))
        destroyed = tuple(i for i, hp in enumerate(self.b.hp[:4]) if hp == 0)
        for d in self.board.detect_native(l.board_image(img), destroyed=destroyed,
                                          pool=self.pool if not l.is_reference else None):
            x, y = l.board_coords(d["x"], d["y"])
            if not (0 <= x < 18 and 0 <= y < 32):
                continue
            if l.is_reference:
                if any((u.x - x) ** 2 + (u.y - y) ** 2 < 5.3 for u in units):
                    continue
                if d["confidence"] < 0.4:
                    continue
                d.update(name="unknown", unit="unknown")
            units.append(Unit(d["name"], d["team"], x, y, d["confidence"], d["unit"], d["hp"],
                              badge=d.get("badge", False)))
        return units

    def process(self, raw, t, *, live=False, device=None, stop=None):
        then = time.perf_counter()
        if device is not None and (not live or stop is None):
            raise ValueError("Разбор записи не допускает ввода.")
        b = self.b
        if self.layout is not None and raw.shape[:2] != self.layout.raw_size[::-1]:
            if live:
                raise RuntimeError("Размер экрана изменился. Подключитесь заново.")
            self.reset()
            b = self.b
        if self.layout_task is not None and self.layout_task.done():
            candidate = self.layout_task.result()
            self.layout_task = None
            if live and 0 <= t - self.last_checked <= .25 and candidate.raw_size == raw.shape[:2][::-1]:
                self.layout = candidate
        if self.layout is None or (
            (not self.layout.aligned or not self.layout.panel or (not b.valid and (not b.started or b.locked)))
            and t - self.last_checked > 0.65 and self.layout_task is None
        ):
            # A failed calibration is already non-actionable. Recheck it off
            # the observation path without blocking the next captured frame.
            if (live and b.valid and self.layout is not None and device is None
                    and (not self.layout.panel or not self.layout.aligned)):
                self.layout_task = self.pool.submit(Layout.detect, raw, video=False)
            else:
                self.layout = Layout.detect(raw, video=not live)
            self.last_checked = t
        l = self.layout
        img = l.cut(raw)
        # Native detector reads the original crop. Overlap its warp with the
        # separate HUD warp. Only reference videos need labels from the view.
        parallel = live and b.valid
        field = self.pool.submit(self._units, l, img, None) if parallel and not l.is_reference else None
        view = l.view(img)
        cards = self.pool.submit(self.hand.detect, view) if parallel else None
        hud = self.hud.read(view, pool=self.pool if parallel else None)
        hand = cards.result() if cards else self.hand.detect(view)
        speed = 4.0 if l.is_reference else 1.0
        if b.locked and device is None and hud["confidence"] > 0.74:
            if self.match:
                self.match.clear()
            self.b = b = Battle()
            self.clock_anchor = None
        self._clock(view, hud, t, speed)
        units = field.result() if field else None
        if hud["confidence"] <= 0.48:
            units = []
        elif units is None:
            units = self._units(l, img, view)
        if live:
            tiny = cv2.resize(view, (54, 96), interpolation=cv2.INTER_AREA)
            if self.last_fingerprint is not None and np.array_equal(self.last_fingerprint, tiny):
                if self.freeze_time is None:
                    self.freeze_time = t
                elif device is not None and t - self.freeze_time > 1.8:
                    b.locked = "Кадр застыл. Ввод остановлен."
            else:
                self.freeze_time = None
            self.last_fingerprint = tiny
        before = len(b.history)
        b.update(hud, hand, units, t, speed=speed)
        lesson = None
        if self.match and live and not l.is_reference:
            lesson = self.match.observe(b, b.history[before:], img, t)
            if lesson and not b.valid:
                b.locked = "Бой завершён. Управление отключено"
        # The ring must be on our side and within 4.5 tiles of an enemy.
        # Never charge for a spell if attribution would be ambiguous.
        possible = (b.valid and len(b.deck) == 8 and not {"rage", "lumberjack"}.intersection(b.deck)
                    and "lumberjack" not in b.enemy_deck
                    and any(u.team == "enemy" and u.y > 11.5 for u in b.units))
        if not possible:
            b.observe_spell(None)
            self.last_ring_scan = -100.0
            self.ring_task = None
        elif not live:
            b.observe_spell(rage_circle(view))
        else:
            # The spell is an optional history hint. Do not stall defensive
            # decisions on large convolutions. Drop results after a gap.
            if self.ring_task is not None and self.ring_task.done():
                ring = self.ring_task.result()
                b.observe_spell(ring if t - self.last_ring_scan < 0.25 else None)
                self.ring_task = None
            if self.ring_task is None and t - self.last_ring_scan >= 0.10:
                self.ring_task = self.pool.submit(rage_circle, view)
                self.last_ring_scan = t
        advice = self.planner.decide(b)
        a = advice.action
        ready = authorized_action(b, l, a) and self.board.backend == "onnx"
        if ready and live:
            if time.perf_counter()-then > .16 or (self.freeze_time is not None and t-self.freeze_time > .14):
                ready = False
        sent = False
        input_ms = 0.0
        disarm_reason = ""
        if device is not None and b.locked:
            # End only the input permission. Keep the stream and UI alive.
            stop.set()
            disarm_reason = b.locked
        elif device is not None:
            if self.board.backend != "onnx":
                raise RuntimeError("Распознавание поля недоступно.")
            if ready and t - self.last_dispatch > 0.48 and not stop.is_set():
                start = l.center_in_hand(hand[a.slot]["box"])
                target = l.target(a.col, a.row)
                if start[1] - l.crop[1] < 0.77 * l.h or target[1] - l.crop[1] > 0.8 * l.h:
                    raise RuntimeError("Положение карт не подтверждено. Жест отменён.")
                input_start = time.perf_counter()
                if a.name in ROLL:
                    sent = device.play(start, target, stop, max_age=ROLL_MARGIN)
                    if not sent:
                        ready = False
                        b.signal = "Перепроверяю цель на свежем кадре"
                else:
                    sent = device.play(start, target, stop)
                input_ms = (time.perf_counter() - input_start) * 1000
                if sent:
                    b.sent(a)
                    if self.match:
                        self.match.sent(b, advice)
                    self.last_dispatch = t
        record = dict(
            t=round(t, 3),
            valid=b.valid,
            elapsed=round(b.elapsed, 2),
            hud=hud,
            hand=hand,
            deck=list(b.deck),
            forms=dict(b.forms),
            hp=list(b.hp),
            elixir=b.elixir,
            source=b.source,
            enemy=round(b.enemy, 2),
            enemy_low=round(max(0, b.enemy - b.enemy_slack), 2),
            enemy_deck=list(b.enemy_deck),
            enemy_guess=forecast(tuple(b.enemy_deck)) if b.valid else None,
            enemy_hand=b.enemy_hand,
            enemy_recent=list(b.enemy_rotation),
            units=[
                dict(name=u.name, team=u.team, x=u.x, y=u.y, hits=u.hits, confidence=u.confidence,
                     hp_fraction=u.hp, unit=u.unit, hp_base_11=stats(u).get("hp"))
                for u in b.units
                if b.valid and u.observed and (u.hits >= 2 or u.confidence >= 0.49)
            ],
            moves=[asdict(e) for e in b.history[before:]],
            reason=advice.reason,
            lesson=lesson,
            situation=advice.context,
            learned_bonus=advice.learned,
            sequence_bonus=round(advice.sequence, 4),
            gate=round(advice.gate, 4),
            weights=advice.weights,
            action=asdict(a) if a else None,
            candidate=asdict(advice.proposal) if advice.proposal else None,
            sent=sent,
            disarm_reason=disarm_reason,
            checking=bool(b.started and not b.valid and not b.locked),
            armable=bool(b.valid and not b.locked and b.good >= 3 and b.clock_ok
                         and not hud.get("clock_estimated") and l.aligned and l.panel),
            ready=ready,
            signal=b.signal,
            calibrated=l.aligned and l.panel,
            input_ms=round(input_ms, 1),
            analysis_ms=round(1000 * (time.perf_counter() - then) - input_ms, 1),
            ms=round(1000 * (time.perf_counter() - then), 1),
        )
        return Result(img, view, l, record, advice.heat)


def report(path, records):
    Path(path).write_text(
        json.dumps(
            {"format": "arena-pilot-1", "frames": records},
            default=lambda x: x.item(),
            ensure_ascii=False,
            indent=1,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


class Movie:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        if not self.cap.isOpened() or not np.isfinite(self.fps) or self.fps <= 0:
            self.cap.release()
            raise ValueError("Не удалось открыть запись.")
        self.duration = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / self.fps
        self.idx = 0

    def seek(self, t):
        self.idx = round(t * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.idx)

    def read(self, sample_rate=8):
        if not self.cap.grab():
            return None
        ok, fr = self.cap.retrieve()
        if not ok:
            return None
        t = self.idx / self.fps
        self.idx += 1
        if 0 < sample_rate < self.fps:
            end = (int(t * sample_rate + 0.5) + 1) * self.fps / sample_rate
            if np.isfinite(end):
                end = round(end)
            while self.idx < end and self.cap.grab():
                self.idx += 1
        return t, fr

    def close(self):
        self.cap.release()
