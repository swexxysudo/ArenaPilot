"""Lightweight native display. All overlays use the exact calibrated crop."""

from __future__ import annotations
from functools import lru_cache
from time import perf_counter
import cv2
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QPainterPath, QImage, QColor, QPen, QFont, QFontMetricsF, QPixmap, QIcon
from PySide6.QtWidgets import QWidget
from .cards import ru

INK = "#f3f4f6"
MUTED = "#a7abb4"
BG = "#111214"
PANEL = "#1a1c1f"
LINE = "#32353a"
MINT = "#98e8c1"
PINK = "#f39591"
PURPLE = "#cea1ed"
GOLD = "#efc989"
BLUE = "#accdfb"


def title(n):
    return ru(n) if n and n != "unknown" else "—"


def duration(t):
    m, s = divmod(int(max(0, t or 0)), 60)
    return f"{m:02}:{s:02}"


def qimage(frame):
    h, w = frame.shape[:2]
    if not frame.flags.c_contiguous:
        frame = frame.copy(order="C")
    # The snapshot owns the full frame until paintEvent returns.
    return QImage(frame.data, w, h, 3 * w, QImage.Format.Format_BGR888)


@lru_cache(maxsize=32)
def _font(size, bold, mono):
    font = QFont("Consolas" if mono else "Segoe UI")
    font.setPixelSize(size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return font, QFontMetricsF(font)


@lru_cache(maxsize=512)
def _fit(text, width, size, bold, mono):
    return _font(size, bold, mono)[1].elidedText(text, Qt.TextElideMode.ElideRight, width)


_ALIGN = {k: Qt.AlignmentFlag.AlignVCenter | flag for k, flag in (
    ("l", Qt.AlignmentFlag.AlignLeft), ("r", Qt.AlignmentFlag.AlignRight),
    ("c", Qt.AlignmentFlag.AlignHCenter))}


def icon():
    pm = QPixmap(128, 128)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#e8ecf1"))
    p.drawRoundedRect(1, 1, 126, 126, 34, 34)
    p.setPen(QPen(QColor(BG), 11, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(26, 91, 64, 27)
    p.drawLine(64, 27, 102, 91)
    p.setBrush(QColor(BG))
    p.drawEllipse(54, 75, 20, 20)
    p.end()
    return QIcon(pm)


class Dashboard(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(740, 505)
        self.snapshot = None
        self.display_ms = None
        self.mode = "Разбор записи"
        self.timeline = []
        self.map_on = True
        self.more = False
        self.details = False
        self.empty = "Загружаю модели…"

    @staticmethod
    def _hand_key(r):
        # Refresh animated portraits periodically, and every changed decision immediately.
        return (int(r["t"] * 8), (r["candidate"] or {}).get("slot"), bool(r["action"]),
                tuple(f"{w * 100:.0f}" for w in r["weights"]),
                tuple((d["name"], d.get("variant"), d["playable"], d["box"]) for d in r["hand"]))

    def show_result(self, r):
        prev = self.snapshot
        self.snapshot = r
        for e in r.record["moves"]:
            self.timeline.append(e)
        if len(self.timeline) > 120:
            self.timeline = self.timeline[-120:]
        if (prev and not self.more and not self.details
                and prev.record["deck"] == r.record["deck"]
                and prev.record["enemy_deck"] == r.record["enemy_deck"]):
            # Keep the unchanged deck panel in Qt's backing store.
            scale = min(self.width() / 880, self.height() / 626)
            bottom = -49 if self._hand_key(prev.record) == self._hand_key(r.record) else 125
            self.update(0, 0, self.width(), round(self.height() / 2 + bottom * scale))
            self.update(0, 0, round(self.width() / 2 - 112 * scale), self.height())
        else:
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        try:
            self.render_scene(p, event.region())
        finally:
            p.end()
        snap = self.snapshot
        if snap and snap.captured_at is not None and "display_ms" not in snap.record:
            self.display_ms = round(1000 * (perf_counter() - snap.captured_at), 1)
            snap.record["display_ms"] = self.display_ms

    def render_scene(self, p, dirty):
        scale = min(self.width() / 880, self.height() / 626)
        p.translate((self.width() - 880 * scale) * 0.5, (self.height() - 626 * scale) * 0.5)
        p.scale(scale, scale)

        def rect(x, y, w, h, r=10, fill=PANEL, border=None):
            p.setBrush(QColor(fill))
            p.setPen(QPen(QColor(border), 1) if border else Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(x, y, w, h), r, r)

        def text(x, y, w, h, s, size=14, color=INK, bold=False, align="l", mono=False):
            p.setFont(_font(size, bold, mono)[0])
            p.setPen(QColor(color))
            p.drawText(QRectF(x, y, w, h), _ALIGN[align], _fit(str(s), w, size, bold, mono))

        def line(x, y, x2, y2, c=LINE, width=1):
            p.setPen(QPen(QColor(c), width))
            p.drawLine(QPointF(x, y), QPointF(x2, y2))

        def picture(frame, x, y, w, h, r):
            p.save()
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(x, y, w, h), r, r)
            p.setClipPath(clip)
            if w > 100:
                # Resize the preview once at physical screen resolution. Keep analysis pixels untouched.
                factor = scale * self.devicePixelRatioF()
                frame = cv2.resize(frame, (round(w * factor), round(h * factor)))
                pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
                img = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0],
                             QImage.Format.Format_RGB32)
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            else:
                img = qimage(frame)
            p.drawImage(QRectF(x, y, w, h), img)
            p.restore()

        snap = self.snapshot
        if not snap:
            rect(0, 0, 880, 626, 12, PANEL)
            p.drawPixmap(418, 260, icon().pixmap(44, 44))
            text(20, 322, 840, 35, self.empty, 19, INK, True, "c")
            return
        im, L, r = snap.image, snap.layout, snap.record
        hud = r["hud"]
        valid = r["valid"]
        a = r["action"]
        candidate = r["candidate"]
        ready = a is not None
        rect(0, 0, 320, 626, 10, "#08090a")
        fit = min(316 / L.w, 622 / L.h)
        width, height = L.w * fit, L.h * fit
        x0, y0 = 160 - width / 2, 313 - height / 2
        picture(im, x0, y0, width, height, 8)

        def at(x, y):
            sx, sy = L.project(x, y)
            return x0 + sx * fit, y0 + sy * fit

        if self.map_on and valid:
            for u in r["units"]:
                px, py = at(u["x"], u["y"])
                c = PINK if u["team"] == "enemy" else BLUE
                p.setPen(QPen(QColor(c), 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(px, py), 9, 5)
                if u["name"] != "unknown" and u["hits"] >= 2:
                    label = title(u["name"])
                    w = min(114, 10 + len(label) * 6.5)
                    tx = max(x0, min(x0 + width - w, px - w / 2))
                    rect(tx, py - 41, w, 17, 4, "#e60a101d")
                    text(tx + 2, py - 41, w - 4, 17, label, 10, c, True, "c")
            if candidate and snap.heat is not None:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#ab5de9c7" if ready else "#9987bcff"))
                for row, col in zip(*(snap.heat > 0.34).nonzero()):
                    qx, qy = at(float(col) + 0.5, float(row) + 0.5)
                    size = 2 + 3.5 * float(snap.heat[row, col])
                    p.drawEllipse(QPointF(qx, qy), size, size)
                px, py = at(candidate["col"] + 0.5, candidate["row"] + 0.5)
                cc = MINT if ready else BLUE
                p.setPen(QPen(QColor(cc), 2.6))
                p.setBrush(QColor("#443bffd2" if ready else "#3387bcff"))
                p.drawEllipse(QPointF(px, py), 14, 14)
                line(px - 5, py, px + 5, py, cc, 2.4)
                line(px, py - 5, px, py + 5, cc, 2.4)
                bx, by, br, bb = r["hand"][candidate["slot"]]["box"]
                l, t = L.hand_point(bx, by)
                rr, bt = L.hand_point(br, bb)
                rect(
                    x0 + fit * l - 1,
                    y0 + fit * t - 1,
                    (rr - l) * fit + 2,
                    (bt - t) * fit + 2,
                    6,
                    "#00000000",
                    cc,
                )
        # Keep the action and the target visible next to the live image.
        ink = MINT if ready else BLUE
        clock = duration(hud["clock"]) if hud["clock"] is not None else "–:–"
        if hud.get("clock_estimated"):
            clock = "≈ " + clock
        mode = self.mode + ("  ·  Доп. время" if hud["overtime"] else "")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(ink if valid else MUTED))
        p.drawEllipse(QPointF(357, 16), 3.5, 3.5)
        text(369, 3, 295, 25, mode, 13, MUTED, True)
        text(663, 2, 163, 28, clock, 23, GOLD if hud["overtime"] else INK, True, "r", True)
        if hud.get("multiplier"):
            text(830, 4, 48, 24, f"×{hud['multiplier']}", 14, MUTED, True, "r")
        hero = title(a["name"]) if a else "Ждать" if valid else "Поиск арены"
        text(353, 35, 327, 49, hero, 32 if len(hero) < 17 else 23, INK, True)
        if candidate:
            label = "Отправлено" if r["sent"] else "Клетка" if a else "Возможный ход"
            text(680, 36, 197, 20, label, 12, MUTED, False, "r")
            value = f"{candidate['col'] + 1} × {candidate['row'] + 1}" if a else title(candidate["name"])
            text(680, 55, 197, 28, value, 17, ink, True, "r")
        text(354, 84, 522, 24, r["signal"] or r["reason"], 15, ink)
        info = [f"Анализ {r.get('analysis_ms', r['ms'])} мс"]
        if "cycle_ms" in r:
            info[:0] = [f"Цикл {r['cycle_ms']:.0f} мс", f"Захват {r['capture_ms']:.0f} мс"]
        if r.get("input_ms"):
            info.append(f"Ввод {r['input_ms']:.0f} мс")
        if candidate:
            info.append(f"Сигнал хода {r['gate'] * 100:.0f}%")
        if not r["calibrated"]:
            info.insert(0, "Сетка не подтверждена")
        text(354, 116, 523, 20, "    ·    ".join(info), 12, MUTED)
        line(354, 151, 877, 151)
        for k, (name, amount, color) in enumerate(
            [("Ваш эликсир", r["elixir"], PURPLE), ("Соперник ≈", r["enemy"], PINK)]
        ):
            yy = 169 + k * 32
            text(354, yy, 115, 24, name, 14, INK, True)
            for i in range(10):
                x = 472 + i * 28
                rect(x, yy + 8, 24, 8, 2, LINE)
                if amount is not None and valid:
                    f = min(1.0, amount - i)
                    if f > 0:
                        rect(x, yy + 8, 24 * f, 8, 2, color if k == 0 else "#694044")
                    if k == 1 and r["enemy_low"] > i:
                        rect(x, yy + 8, 24 * min(1, r["enemy_low"] - i), 8, 2, color)
            s = "—"
            if amount is not None and valid:
                s = (
                    (("≈ " if r["source"] != "bar" else "") + f"{amount:.1f}")
                    if k == 0
                    else f"{r['enemy_low']:.1f}–{amount:.1f}"
                )
            text(761, yy, 116, 24, s, 15, color, True, "r", True)
        if self.details and r.get("enemy_guess"):
            text(354, 228, 508, 21, "Прогноз состава колоды  •  " + title(r["enemy_guess"]), 12, GOLD, True)
        else:
            text(354, 228, 508, 21, "Эликсир соперника рассчитан по замеченным ходам", 12, MUTED)
        line(354, 261, 877, 261)
        redraw_hand = dirty.intersects(p.transform().mapRect(QRectF(335, 268, 546, 165)).toAlignedRect())
        if redraw_hand:
            text(354, 273, 310, 24, "Карты в руке", 16, INK, True)
            text(523, 274, 236, 23, "Вес карты при выборе хода", 12, MUTED, False, "r")
            text(781, 273, 96, 24, "Далее", 14, MUTED, True, "c")
            line(772, 279, 772, 420)
        for i, d in enumerate(r["hand"] if redraw_hand else ()):
            x = 349 + i * 104 if i < 4 else 780
            chosen = bool(candidate and candidate["slot"] == i)
            bx, by, br, bb = d["box"]
            if chosen:
                rect(x+19, 303, 60, 72, 8, BG, ink)
            if d["name"] != "unknown":
                picture(snap.view[by:bb, bx:br], x+22, 306, 54, 66, 6)
            else:
                rect(x+22, 306, 54, 66, 6, PANEL, LINE)
                text(x+22, 306, 54, 66, "?", 20, MUTED, True, "c")
            caption = title(d["name"])
            text(x, 378, 98, 22, caption, 11 if len(caption) > 13 else 12,
                 INK if d["playable"] or i == 4 else MUTED, True, "c")
            if i < 4:
                weight = f"{r['weights'][i] * 100:.0f}%" if candidate else "Доступна"
                text(x, 399, 98, 23, weight if d["playable"] else "—", 14,
                     ink if chosen else MUTED, chosen, "c", bool(candidate))
            elif d.get("cost") is not None:
                text(x, 399, 98, 23, f"Эликсир {d['cost']}", 12, MUTED, False, "c")
        if not dirty.intersects(p.transform().mapRect(QRectF(335, 443, 546, 184)).toAlignedRect()):
            return
        line(354, 444, 877, 444)
        if self.details:
            for k, deck in enumerate((r["enemy_hand"], r["enemy_recent"])):
                y = 454 + 51 * k
                text(
                    354,
                    y,
                    495,
                    18,
                    (
                        "Возможные карты в руке соперника"
                        if not k
                        else "Ходы соперника от старых к новым"
                    ),
                    13,
                    MUTED,
                    True,
                )
                for i in range(4):
                    x = 354 + i * 127
                    rect(x, y + 21, 122, 23, 5, PANEL)
                    text(
                        x + 4,
                        y + 21,
                        114,
                        23,
                        title(deck[i]) if i < len(deck) else "?",
                        12,
                        PINK,
                        False,
                        "c",
                    )
            line(354, 563, 862, 563)
            for side, hp in enumerate((r["hp"][:2], r["hp"][2:4])):
                x = 354 + 260 * side
                text(
                    x,
                    570,
                    230,
                    18,
                    ("Башни соперника" if not side else "Ваши башни") + "    /    HP",
                    13,
                    MUTED,
                    True,
                )
                text(
                    x,
                    589,
                    240,
                    26,
                    "     ·     ".join(str(v) if v is not None else "—" for v in hp),
                    18,
                    BLUE if side else PINK,
                    True,
                    "l",
                    True,
                )
        elif self.more:
            text(354, 452, 470, 25, "Хроника ходов от начала боя", 12, MUTED, True)
            for i, e in enumerate(reversed(self.timeline[-5:])):
                y = 480 + i * 26
                enemy = e["team"] == "enemy"
                text(354, y, 70, 23, duration(e["t"]), 13, MUTED, False, "l", True)
                text(432, y, 125, 23, "Соперник ≈" if enemy else "Игрок", 14, PINK if enemy else BLUE, True)
                text(568, y, 290, 23, title(e["name"]), 14, INK)
            if not self.timeline:
                text(354, 492, 500, 34, "Замеченные ходы появятся здесь", 15, MUTED)
        else:
            for k, deck in enumerate((r["deck"], r["enemy_deck"])):
                y = 455 + 88 * k
                color = PINK if k else BLUE
                text(354, y, 412, 22, "Карты соперника" if k else "Ваша колода", 15, INK, True)
                text(787, y, 90, 22, f"{len(deck)} / 8", 14, color, True, "r", True)
                if not deck:
                    text(354, y+28, 520, 27, "Пока нет замеченных карт" if k else "Жду появления карт", 13, MUTED)
                    continue
                for i in range(8):
                    x = 354 + i % 4 * 132
                    ty = y + 26 + 25 * (i // 4)
                    c = deck[i] if i < len(deck) else None
                    text(x, ty, 128, 23, title(c), 12 if len(title(c)) > 16 else 13, color if c else MUTED)
