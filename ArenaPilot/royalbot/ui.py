from __future__ import annotations
import ctypes
import os
from pathlib import Path
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QSizePolicy,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
    QVBoxLayout,
    QWidget,
)

from . import android
from .hand import HandDetector, COSTS
from .hand_profile import add_sample, remove_sample, list_samples, DEFAULT_PROFILE
from .dashboard import Dashboard, icon, title, duration
from .engine import Analyzer, Movie, DEMO, report
from .learning import Memory
from .sequence import SequencePrior

STYLE = """
QWidget {color:#ebedef; font-family:"Segoe UI";font-size:13px;}
QMainWindow,QDialog,QMessageBox {background:#111214;}
QLabel#brand {font-size:20px;font-weight:700;letter-spacing:-.4px;}
QLabel#note {color:#adb0b8;font-size:13px;}
QPushButton, QComboBox, QLineEdit {
  border:1px solid #383b41; background:#212326;border-radius:7px;
  min-height:32px; padding:0 11px;font-weight:600;}
QPushButton#flat, QPushButton#tab {background:transparent;color:#bec1c8;border-color:transparent;padding:0 9px;}
QPushButton:hover, QPushButton#flat:hover, QPushButton#tab:hover, QComboBox:hover {
  background:#2a2d32;color:#ffffff;border-color:#404349;}
QPushButton:pressed, QPushButton#flat:pressed {background:#17191b;}
QPushButton#tab:checked,QPushButton#flat:checked {background:#2c2f34;color:#ffffff;}
QPushButton#primary {background:#e8ecf1;border-color:#e8ecf1;color:#141619;}
QPushButton#primary:hover {background:#ffffff;}
QPushButton#primary:pressed {background:#c9d1da;}
QPushButton#stop {background:#3a2327;color:#ffb5b4;border-color:#75474a;}
QPushButton#stop:hover {background:#55292d;}
QPushButton:disabled,QPushButton#primary:disabled,QPushButton#flat:disabled {
  color:#84878e;background:#1a1b1e;border-color:transparent;}
QPushButton:focus,QPushButton#flat:focus,QPushButton#tab:focus,QComboBox:focus,QLineEdit:focus {
  border:1px solid #93bcf9;}
QComboBox {padding-right:22px;}
QComboBox QAbstractItemView {background:#24262a;color:#f4f5f7;selection-background-color:#394351;}
QCheckBox {spacing:7px;color:#c5c6cb;}
QCheckBox::indicator {width:13px;height:13px;border:1px solid #70757f;border-radius:4px;}
QCheckBox::indicator:checked {background:#c3d9fe;border:3px solid #405371;width:9px;height:9px;}
QSlider::groove:horizontal {height:4px;border-radius:2px;background:#383b41;}
QSlider::sub-page:horizontal {background:#c1d5f7;border-radius:2px;}
QSlider::handle:horizontal {background:#f0f3f9;width:12px;margin:-4px 0;border-radius:6px;}
QSlider::handle:horizontal:focus {background:#91bdff;}
QToolTip {color:white;background:#24262a;border:1px solid #494d55;padding:5px;}
QTableWidget {background:#191b1e;border:1px solid #34363b;gridline-color:#2d3035;}
QTableWidget::item:selected {background:#283849;color:#d9e7ff;}
QHeaderView::section {background:#222529;border:0;padding:7px;color:#d1d4db;}
"""


def button(text, fn, name=""):
    w = QPushButton(text)
    w.setObjectName(name)
    w.clicked.connect(fn)
    w.setCursor(Qt.CursorShape.PointingHandCursor)
    return w


def note(text):
    w = QLabel(text)
    w.setObjectName("note")
    return w


class Stream(QThread):
    frame = Signal(object, float)
    message = Signal(str)
    error = Signal(str)
    done = Signal()

    def __init__(self, path=None, serial=None, *, blue=False):
        super().__init__()
        self.path, self.serial = path, serial
        self.blue = blue
        self.stopping = threading.Event()
        self.disarmed = threading.Event()
        self.disarmed.set()
        self.pause = False
        self.seek = None
        self.reload_profile = False
        self.memory = None
        self.rate = 1.0
        self.end = False
        self.pending_lock = threading.Lock()
        self.latest = None
        self.skipped = deque(maxlen=1000)

    def publish_live(self, sample):
        # A queued Qt event must never retain a chain of full-resolution images.
        with self.pending_lock:
            notify = self.latest is None
            if not notify:
                self.skipped.append(self.latest.record)
            self.latest = sample
        if notify:
            self.frame.emit(None, 0.0)

    def take_live(self):
        with self.pending_lock:
            batch = self.latest, self.skipped
            self.latest = None
            self.skipped = deque(maxlen=1000)
            return batch

    def stop(self):
        self.disarmed.set()
        self.stopping.set()

    def run(self):
        movie = None
        device = None
        a = None
        focus_pool = None
        try:
            if self.blue:
                self.message.emit("Подключаю BlueStacks…")
                self.serial = android.bluestacks()
                if self.stopping.is_set():
                    return
            a = Analyzer(memory=self.memory)
            device = android.Emulator(self.serial) if self.serial else None
            if self.blue:
                device.use_rgba = True
                device.video = True
                device.background_swipe = True
                device.prepare_focus()
                focus_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="focus")
            if not device:
                movie = Movie(self.path)
            self.message.emit(
                a.hand.profile_error or ("Наблюдение • ввод отключён" if device else "Видео • ввод отключён")
            )
            start = time.perf_counter()
            waiting = False
            check_at = 0.0
            focus_check = None
            previous_guard = None
            results = deque(maxlen=50)
            last_result = None
            while not self.stopping.is_set():
                if self.blue and device.swipe is not None and (waiting or self.pause):
                    device.check_swipe()
                if self.reload_profile:
                    self.reload_profile = False
                    a.hand = HandDetector(profile=DEFAULT_PROFILE)
                    a.reset()
                seek = self.seek
                if seek is not None and movie:
                    self.seek = None
                    self.end = False
                    movie.seek(seek)
                    a.reset()
                elif self.pause or self.end:
                    self.stopping.wait(0.04)
                    continue
                tick = time.perf_counter()
                if movie:
                    pair = movie.read(10)
                    if pair is None:
                        self.end = True
                        self.done.emit()
                        continue
                    t, raw = pair
                    sample = a.process(raw, t)
                else:
                    # Activation is sampled before capture, so an old frame can
                    # never be retroactively armed while inference is underway.
                    guard = self.disarmed
                    armed = not guard.is_set()
                    if previous_guard is not guard:
                        device.after = tick
                        previous_guard = guard
                    # Overlap periodic checks with capture and inference. Block
                    # at the original deadline. Each actual gesture retains
                    # its own separate, synchronous foreground verification.
                    focused = True
                    if self.blue and tick >= check_at - 0.12 and focus_check is None:
                        focus_check = focus_pool.submit(device._check_focus)
                    if focus_check and (focus_check.done() or tick >= check_at):
                        focused = focus_check.result()
                        focus_check = None
                        check_at = tick + 0.25 if focused else 0
                    if not focused:
                        device.close_feed()
                        if armed:
                            guard.set()
                        if not waiting:
                            waiting = True
                            self.message.emit("Откройте Clash Royale в BlueStacks")
                            a.reset()
                        self.stopping.wait(0.65)
                        continue
                    if waiting:
                        device.after = tick
                        results.clear()
                        self.message.emit("Наблюдение • ввод отключён")
                        waiting = False
                    raw = device.capture()
                    captured = time.perf_counter()
                    if self.stopping.is_set():
                        break
                    sample = a.process(
                        raw,
                        time.perf_counter() - start,
                        live=True,
                        device=device if armed else None,
                        stop=guard,
                    )
                    finished = time.perf_counter()
                    sample.captured_at = captured
                    sample.record["video_feed"] = device.streamed
                    if device.swipe_ms is not None:
                        sample.record["swipe_completion_ms"] = device.swipe_ms
                    if device.swipe is not None:
                        sample.record["swipe_pending"] = True
                    sample.record["board_gpu"] = bool(getattr(a.board.net, "gpu", False))
                    results.append(finished)
                    if len(results) >= 5:
                        sample.record["fps"] = round((len(results) - 1) / max(0.001, finished - results[0]), 1)
                    sample.record["capture_ms"] = round((captured - tick) * 1000, 1)
                    sample.record["cycle_ms"] = round((finished - tick) * 1000, 1)
                    if last_result is not None:
                        sample.record["interval_ms"] = round((finished - last_result) * 1000, 1)
                    last_result = finished
                if self.stopping.is_set():
                    break
                if movie:
                    self.frame.emit(sample, movie.duration)
                else:
                    self.publish_live(sample)
                interval = 0.1 / self.rate if movie else (0.0 if self.blue else 0.155)
                delay = interval - (time.perf_counter() - tick)
                if delay > 0:
                    self.stopping.wait(delay)
        except Exception as exc:
            self.disarmed.set()
            traceback.print_exc()
            if not self.stopping.is_set():
                self.error.emit(str(exc) or type(exc).__name__)
        finally:
            if focus_pool:
                focus_pool.shutdown()
            if device:
                device.close_focus()
                device.close_feed()
                try:
                    device.check_swipe(closing=True)
                except (RuntimeError, OSError) as exc:
                    self.disarmed.set()
                    if not self.stopping.is_set():
                        self.error.emit(str(exc))
            if a is not None:
                a.pool.shutdown()
            if movie:
                movie.close()


class DeviceDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Подключить эмулятор")
        self.setMinimumWidth(525)
        self.setModal(True)
        box = QVBoxLayout(self)
        box.setContentsMargins(25, 24, 25, 24)
        box.setSpacing(14)
        box.addWidget(QLabel("Включите ADB в эмуляторе и откройте бой 1 на 1."))
        box.addWidget(note("Нужен вертикальный экран целиком. Подойдёт 720 × 1280."))
        row = QHBoxLayout()
        self.serial = QComboBox()
        row.addWidget(self.serial, 1)
        row.addWidget(button("Обновить", lambda: self.scan()))
        box.addLayout(row)
        row = QHBoxLayout()
        self.address = QLineEdit()
        self.address.setPlaceholderText("127.0.0.1:порт из настроек эмулятора")
        row.addWidget(self.address, 1)
        row.addWidget(button("Подключить", self.attach))
        box.addLayout(row)
        self.help = note("")
        self.help.setMaximumWidth(490)
        self.help.setWordWrap(True)
        box.addWidget(self.help)
        self.ok = button("Начать наблюдение", self.accept, "primary")
        box.addWidget(self.ok)
        self.ok.setEnabled(False)
        self.serial.currentIndexChanged.connect(
            lambda _: self.ok.setEnabled(bool(self.serial.currentData()))
        )
        QTimer.singleShot(100, self.scan)

    def scan(self, pick=None):
        self.serial.clear()
        self.serial.addItem("Выберите устройство", None)
        try:
            for n in android.devices():
                self.serial.addItem(n, n)
            if pick:
                self.serial.setCurrentIndex(max(0, self.serial.findData(pick)))
            self.help.setText(
                "Управление включается отдельно в главном окне."
                if self.serial.count() > 1
                else "Нет устройств. Проверьте отладку и укажите адрес только своего эмулятора."
            )
        except Exception as exc:
            self.help.setText(str(exc))

    def attach(self):
        try:
            self.scan(android.connect(self.address.text()))
        except Exception as exc:
            self.help.setText(str(exc))


class SampleDialog(QDialog):
    def __init__(self, parent, result):
        super().__init__(parent)
        self.setWindowTitle("Исправление распознавания карт")
        self.setMinimumWidth(480)
        self.result = result
        self.changed = False
        box = QVBoxLayout(self)
        box.setSpacing(14)
        box.setContentsMargins(22, 22, 22, 22)
        box.addWidget(QLabel("Выберите слот с ошибкой и укажите правильную карту."))
        self.slot = QComboBox()
        self.card = QComboBox()
        self.variant = QComboBox()
        for i, c in enumerate(result.record["hand"]):
            self.slot.addItem((str(i + 1) if i < 4 else "Далее") + "  •  " + title(c["name"]), i)
        for k in sorted(COSTS, key=title):
            self.card.addItem(title(k) + "  •  " + k, k)
        for n, k in [("Обычная", "base"), ("Эволюция", "evolution"), ("Герой", "hero")]:
            self.variant.addItem(n, k)
        form = QFormLayout()
        for t, w in (("Слот", self.slot), ("Карта", self.card), ("Вариант", self.variant)):
            form.addRow(t, w)
        box.addLayout(form)
        self.slot.currentIndexChanged.connect(self.sync)
        self.sync()
        box.addWidget(note("Сохранится только числовой образец карты на этом ПК."))
        box.addWidget(button("Добавить образец", self.save, "primary"))
        self.rows = QComboBox()
        box.addWidget(self.rows)
        self.delete = button("Удалить выбранный образец", self.remove)
        box.addWidget(self.delete)
        self.refresh()

    def refresh(self):
        self.rows.clear()
        for item in list_samples():
            self.rows.addItem(
                f"№ {item['index'] + 1}     {title(item['name'])}    /    {item['variant']}", item["index"]
            )
        self.delete.setEnabled(self.rows.count() > 0)

    def sync(self):
        card = self.result.record["hand"][self.slot.currentIndex()]
        self.card.setCurrentIndex(self.card.findData(card["name"]))
        self.variant.setCurrentIndex(max(0, self.variant.findData(card["variant"])))

    def save(self):
        try:
            add_sample(
                HandDetector(),
                self.result.view,
                self.slot.currentData(),
                self.card.currentData(),
                self.variant.currentData(),
            )
            self.changed = True
            self.accept()
        except ValueError as exc:
            QMessageBox.warning(self, "Образец", str(exc))

    def remove(self):
        try:
            remove_sample(self.rows.currentData())
            self.changed = True
            self.refresh()
        except ValueError as exc:
            QMessageBox.warning(self, "Профиль", str(exc))


def context_title(key):
    if key.startswith("def:"):
        enemy = key[4:]
        return "Защита" if enemy == "unknown" else "Против карты «" + title(enemy) + "»"
    return {"push": "Поддержка атаки", "full": "Запас от 8 эликсира",
            "cycle": "Запас до 8 эликсира"}.get(key, "Другой ход")


class CardGuide(QDialog):
    def __init__(self,parent):
        from .guide import row, CARDS
        from urllib.parse import quote
        super().__init__(parent)
        self.setWindowTitle("Arena Pilot   •   Карты")
        self.resize(895,590)
        box=QVBoxLayout(self)
        box.setContentsMargins(18,18,18,18)
        box.setSpacing(12)
        head=QHBoxLayout()
        title=QLabel(f"Карты · {len(CARDS)}")
        title.setObjectName("brand")
        head.addWidget(title)
        head.addSpacing(15)
        self.search=QLineEdit()
        self.search.setPlaceholderText("Название или эффект, например «оглушает»")
        head.addWidget(self.search)
        head.addWidget(button("Закрыть",self.accept))
        box.addLayout(head)
        box.addWidget(note("Уровень 11   •   Данные на одного бойца   •   HP со щитом показаны отдельно   •   R — радиус в клетках"))
        self.table=QTableWidget(0,6)
        t=self.table
        t.setHorizontalHeaderLabels(["Карта","Эликсир","HP","Урон","Удар каждые, с","Дальность / зона"])
        t.verticalHeader().hide()
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setSectionResizeMode(0,QHeaderView.Stretch)
        box.addWidget(t)
        self.info=QLabel()
        self.info.setMinimumHeight(44)
        self.info.setWordWrap(True)
        box.addWidget(self.info)
        bottom=QHBoxLayout()
        bottom.addWidget(note("Базовые формы. Баланс и уровни в бою могут отличаться. Для Бревна и бочки указаны ширина и длина."))
        bottom.addStretch()
        self.link=QLabel()
        self.link.setOpenExternalLinks(True)
        bottom.addWidget(self.link)
        box.addLayout(bottom)
        rows=sorted((row(s),s) for s in CARDS)
        def show_card():
            idx=t.currentRow()
            if idx<0:
                self.info.setText("Совпадений нет")
                self.link.clear()
                return
            data,slug=rows[idx]
            self.info.setText(data[0]+"  •  "+data[-1])
            page=CARDS[slug]['wiki']
            url=("https://clash-royale.fandom.com/ru/wiki/"+quote(page.replace(' ','_'))
                 if page else "https://crtool.app/en/units/"+slug+"/")
            self.link.setText(f'<a style="color:#adcfff" href="{url}">{"Вики" if page else "crtool"} ↗</a>')
        def norm(s):
            return s.casefold().replace("ё","е").replace("-"," ").replace(".","")
        def search(q):
            first=None
            for i,(data,slug) in enumerate(rows):
                hide=norm(q.strip()) not in norm(' '.join((slug,data[0],data[-1])))
                t.setRowHidden(i,hide)
                if not hide and first is None:
                    first=i
            t.setCurrentCell(-1 if first is None else first,0)
            show_card()
        t.setRowCount(len(rows))
        for i,(data,slug) in enumerate(rows):
            for j,val in enumerate(data[:-1]):
                cell=QTableWidgetItem(val)
                if j:
                    cell.setTextAlignment(Qt.AlignCenter)
                t.setItem(i,j,cell)
        t.currentCellChanged.connect(show_card)
        self.search.textChanged.connect(search)
        search("")


class ExperienceDialog(QDialog):
    def __init__(self, parent, memory):
        super().__init__(parent)
        self.memory = memory
        self.setWindowTitle("Arena Pilot  •  Опыт")
        self.resize(760, 510)
        body = QVBoxLayout(self)
        body.setContentsMargins(20, 18, 20, 18)
        body.setSpacing(12)
        head = QHBoxLayout()
        name = QLabel("Опыт боёв")
        name.setObjectName("brand")
        head.addWidget(name)
        head.addStretch()
        self.enabled = QCheckBox("Учиться и применять опыт")
        self.enabled.clicked.connect(lambda on: self.change("on" if on else "off"))
        head.addWidget(self.enabled)
        body.addLayout(head)
        metrics = SequencePrior().metrics
        summary = f"Нейросеть обучена на {metrics['train']:,} ходах из {metrics['games'][0]:,} боёв."
        training = note(summary.replace(",", " ") + " Ваш опыт показан ниже.")
        body.addWidget(training)
        self.stats = QLabel()
        self.recent = note("")
        body.addWidget(self.stats)
        body.addWidget(self.recent)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Ситуация", "Карта", "Ходы", "Оценка", "Поправка"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        body.addWidget(self.table, 1)
        hint = note("Оценка относится к последнему бою. Она учитывает изменение здоровья башен за 6 секунд "
                    "и результат матча. Поправка меняет приоритет карты по опыту до 200 боёв. "
                    "Минус снижает приоритет, плюс повышает. Отключение сохраняет историю.")
        hint.setWordWrap(True)
        body.addWidget(hint)
        actions = QHBoxLayout()
        self.undo = button("Отменить последний бой", lambda: self.change("undo"))
        self.reset = button("Сбросить опыт", lambda: self.change("reset"), "stop")
        actions.addWidget(self.undo)
        actions.addWidget(self.reset)
        actions.addStretch()
        actions.addWidget(button("Готово", self.accept, "primary"))
        body.addLayout(actions)
        self.refresh()

    def change(self, action):
        if action in ("reset", "undo"):
            message = ("Удалить весь накопленный опыт?" if action == "reset"
                       else "Удалить последний бой и пересчитать поправки?")
            if QMessageBox.question(self, "Опыт боёв", message,
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        self.memory.change(action)
        self.refresh()

    def refresh(self):
        m = self.memory
        self.enabled.setChecked(m.enabled)
        self.undo.setEnabled(bool(m.count))
        self.reset.setEnabled(bool(m.count))
        self.stats.setText(f"Бои  {m.count}       Победы  {m.wins}       Поражения  {m.count - m.wins}"
                           f"       Подтверждённые ходы  {m.plays}")
        self.table.setRowCount(0)
        if not m.latest or m.error:
            self.recent.setText(m.error or "После боя оставьте итоговый экран открытым на пару секунд.")
            return
        ts, ours, theirs, changes = m.latest
        stamp = time.strftime("%d.%m  %H:%M", time.localtime(ts))
        self.recent.setText(f"Последний бой   •   {stamp}   •   {ours}–{theirs}")
        self.table.setRowCount(len(changes))
        for i, (ctx, card, score, plays) in enumerate(changes):
            weight = m.weights.get((ctx, card), 0.)
            for j, value in enumerate((context_title(ctx), title(card), str(plays),
                                       f"{score:+.2f}", f"{weight:+.3f}")):
                item = QTableWidgetItem(value)
                if j >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, item)


class Window(QMainWindow):
    def __init__(self, autostart=True):
        super().__init__()
        self.setWindowTitle("Arena Pilot   •   Clash Royale")
        self.setWindowIcon(icon())
        self.stream = None
        self.memory = Memory()
        self.records = []
        self.live = False
        self.current_path = DEMO
        self.total = 0
        self.closing = False
        pane = QWidget()
        self.setCentralWidget(pane)
        body = QVBoxLayout(pane)
        body.setContentsMargins(20, 14, 20, 10)
        body.setSpacing(12)
        top = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(icon().pixmap(34, 34))
        top.addWidget(logo)
        brand = QLabel("Arena Pilot")
        brand.setObjectName("brand")
        top.addWidget(brand)
        top.addSpacing(10)
        self.status = note("Загрузка…")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status.setMinimumWidth(80)
        self.status.setWordWrap(True)
        self.status.setFixedHeight(38)
        top.addWidget(self.status, 1)
        if DEMO.is_file():
            top.addWidget(button("Демо", lambda: self.video(DEMO), "flat"))
        top.addWidget(button("Открыть видео", self.open_movie))
        top.addWidget(button("Эмулятор", self.emulator))
        top.addWidget(button("BlueStacks", self.bluestacks, "primary"))
        body.addLayout(top)
        self.dash = Dashboard()
        body.addWidget(self.dash, 1)
        bar = QHBoxLayout()
        self.pause = button("Пауза", self.toggle)
        self.pause.setFixedWidth(112)
        self.pause.setToolTip("Пауза и продолжение по клавише Пробел")
        self.progress = QSlider(Qt.Orientation.Horizontal)
        self.progress.setRange(0, 1000)
        self.progress.setAccessibleName("Позиция в записи")
        self.progress.sliderReleased.connect(self.seek)
        self.progress.actionTriggered.connect(self.click_seek)
        self.timer = note("00:00  /  00:00")
        self.speed = QComboBox()
        self.speed.setAccessibleName("Скорость воспроизведения")
        for text, rate in [("0,5×", 0.5), ("1×", 1.0), ("1,5×", 1.5), ("2×", 2.0)]:
            self.speed.addItem(text, rate)
        self.speed.setCurrentIndex(1)
        self.speed.currentIndexChanged.connect(self.rate_changed)
        for w in [self.pause, self.progress, self.timer, self.speed]:
            bar.addWidget(w, 1 if w == self.progress else 0)
        self.live_label = QLabel("Только наблюдение")
        self.live_label.setToolTip("Окно — время от получения кадра до завершения его отрисовки в Qt. "
                                   "Передача из BlueStacks и отклик сервера сюда не входят.")
        self.auto = button("Включить автоигру", self.arm, "primary")
        self.stop_btn = button("Стоп  ·  F8", self.halt, "stop")
        self.live_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bar.addWidget(self.live_label, 1)
        bar.addWidget(self.auto)
        bar.addWidget(self.stop_btn)
        body.addLayout(bar)
        foot = QHBoxLayout()
        foot.setSpacing(3)
        self.tabs = QButtonGroup(self)
        self.decks, self.hist, self.detail = (QPushButton(t) for t in ("Колоды", "Хроника", "Цикл и HP"))
        for tab in (self.decks, self.hist, self.detail):
            tab.setObjectName("tab")
            tab.setCheckable(True)
            tab.setCursor(Qt.CursorShape.PointingHandCursor)
            self.tabs.addButton(tab)
            foot.addWidget(tab)
        self.decks.setChecked(True)
        self.tabs.buttonToggled.connect(self.change_panel)
        foot.addSpacing(15)
        self.map = QCheckBox("Метки и цель")
        self.map.setChecked(True)
        self.map.toggled.connect(self.overlay)
        foot.addWidget(self.map)
        foot.addStretch()
        foot.addWidget(button("Карты", self.show_cards, "flat"))
        self.experience = button(f"Опыт · {self.memory.count}" if self.memory.count else "Опыт",
                                 self.show_experience, "flat")
        self.experience.setToolTip("Открыть опыт боёв и отключить управление")
        foot.addWidget(self.experience)
        self.edit = button("Исправить карту", self.enroll, "flat")
        foot.addWidget(self.edit)
        self.export = button("Отчёт", self.save, "flat")
        self.export.setEnabled(False)
        foot.addWidget(self.export)
        foot.addWidget(button("Справка", self.guide, "flat"))
        body.addLayout(foot)
        self.set_mode(False)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(screen.width() - 40, 1020), min(screen.height() - 55, 870))
        QShortcut(QKeySequence("Space"), self, activated=self.toggle)
        QShortcut(QKeySequence("F8"), self, activated=self.halt)
        self.watch = QTimer(self)
        self.watch.timeout.connect(self.hotkey)
        self.watch.start(20)
        if autostart and DEMO.is_file():
            QTimer.singleShot(10, lambda: self.video(DEMO))
        elif autostart:
            self.status.setText("Источник не выбран")
            self.dash.empty = "Откройте видео или подключите эмулятор"
            for control in (self.pause, self.timer, self.progress, self.speed):
                control.hide()

    def overlay(self, val):
        self.dash.map_on = val
        self.dash.update()

    def change_panel(self, tab, checked):
        if checked:
            self.dash.more = tab is self.hist
            self.dash.details = tab is self.detail
            self.dash.update()

    def set_mode(self, live):
        self.live = live
        self.telemetry = None
        for w in (self.pause, self.progress, self.timer, self.speed):
            w.setVisible(not live)
        for w in (self.live_label, self.auto, self.stop_btn):
            w.setVisible(live)
        self.live_label.setText("Только наблюдение")
        self.auto.setEnabled(False)
        self.edit.setEnabled(False)

    def shutdown(self):
        old = self.stream
        if old is not None:
            old.stop()
            old.wait()
            self.stream = None
            old.deleteLater()

    def start_stream(self, stream):
        self.shutdown()
        self.stream = stream
        self.total = 0
        self.progress.setValue(0)
        self.set_mode(bool(stream.serial) or stream.blue)
        stream.memory = self.memory if self.live else None
        self.records = []
        self.export.setEnabled(False)
        self.dash.timeline = []
        self.dash.snapshot = None
        self.dash.display_ms = None
        self.dash.empty = "Распознаю экран…"
        self.dash.mode = "Наблюдение" if self.live else "Разбор записи"
        self.dash.update()
        self.status.setText("Загрузка…")
        self.pause.setText("Пауза")
        self.rate_changed()
        stream.frame.connect(self.receive)
        stream.error.connect(self.error)
        stream.message.connect(self.message)
        stream.done.connect(self.on_end)
        stream.start()

    def message(self, s):
        if self.sender() == self.stream:
            if self.live and s.startswith("Откройте Clash Royale"):
                self.disarm()
                self.dash.display_ms = None
                self.auto.setEnabled(False)
                self.edit.setEnabled(False)
                self.dash.snapshot = None
                self.dash.empty = s
                self.dash.update()
            self.status.setText(s)

    def video(self, path):
        self.current_path = path
        self.start_stream(Stream(path=path))

    def receive(self, sample, total):
        if self.sender() != self.stream or self.stream.stopping.is_set():
            return
        if sample is None:
            sample, skipped = self.stream.take_live()
            if sample is None:
                return
            self.records.extend(skipped)
            for record in skipped:
                self.dash.timeline.extend(record["moves"])
                if record.get("lesson"):
                    self.status.setText(record["lesson"])
                    self.experience.setText(f"Опыт · {self.memory.count}")
                elif record["disarm_reason"]:
                    self.status.setText("Ввод отключён • наблюдение продолжается")
        r = sample.record
        self.records.append(r)
        self.export.setEnabled(True)
        if len(self.records) > 24000:
            del self.records[:1000]
        self.total = total
        if total:
            self.timer.setText(duration(r["t"]) + "  /  " + duration(total))
            if not self.progress.isSliderDown():
                self.progress.setValue(int(1000 * r["t"] / total))
        armed = self.live and not self.stream.disarmed.is_set()
        if self.live:
            self.auto.setEnabled(not armed and r["armable"])
            if r.get("lesson"):
                self.status.setText(r["lesson"])
                self.experience.setText(f"Опыт · {self.memory.count}")
            elif r["disarm_reason"]:
                self.status.setText("Ввод отключён • наблюдение продолжается")
            elif armed:
                self.status.setText("Ходы на паузе • проверяю экран" if r["checking"] else "Управление включено")
            telemetry = (armed, r.get("video_feed"), r.get("board_gpu"), int(r["t"] * 5))
            if telemetry != self.telemetry:
                self.telemetry = telemetry
                self.live_label.setText(
                    ("Автоигра" if armed else "Наблюдение")
                    + (f"   •   Окно {self.dash.display_ms:.0f} мс" if self.dash.display_ms is not None else "")
                    + (f"   •   {r['fps']:.0f} кадр/с" if "fps" in r else "")
                    + ("   •   GPU" if r.get("board_gpu") else "   •   CPU")
                    + ("   •   H.264" if r.get("video_feed") else "   •   Снимки")
                    + "   •   " + self.stream.serial
                )
            self.dash.mode = ("Пауза" if r["checking"] else "Автоигра") if armed else "Наблюдение"
        self.edit.setEnabled(r["valid"] and not armed)
        self.dash.show_result(sample)

    def error(self, s):
        if self.sender() != self.stream:
            return
        self.auto.setEnabled(False)
        self.dash.empty = "Источник недоступен"
        self.dash.snapshot = None
        self.dash.update()
        self.live_label.setText("Остановлено")
        self.status.setText("Обработка остановлена")
        QMessageBox.warning(self, "Arena Pilot", s)

    def on_end(self):
        if self.sender() != self.stream:
            return
        self.pause.setText("Повторить")
        self.status.setText("Разбор завершён")
        self.progress.setValue(1000)

    def toggle(self):
        if self.stream is None or self.live:
            return
        if self.stream.end or not self.stream.isRunning():
            self.video(self.current_path)
            return
        self.stream.pause = not self.stream.pause
        self.pause.setText("Продолжить" if self.stream.pause else "Пауза")

    def click_seek(self, action):
        if not self.progress.isSliderDown():
            QTimer.singleShot(0, self.seek)

    def seek(self):
        if self.stream and self.total and not self.live:
            self.stream.seek = min(max(0, self.total - 0.15), self.progress.value() * self.total / 1000)
            self.records = []
            self.export.setEnabled(False)
            self.dash.timeline = []
            self.pause.setText("Продолжить" if self.stream.pause else "Пауза")
            self.status.setText("Новый разбор с выбранного момента")

    def rate_changed(self):
        if self.stream:
            self.stream.rate = self.speed.currentData()

    def disarm(self):
        if self.stream:
            self.stream.disarmed.set()
        if self.live:
            self.live_label.setText("Только наблюдение")
            self.status.setText("Ввод отключён")

    def open_movie(self):
        self.disarm()
        path, _ = QFileDialog.getOpenFileName(
            self, "Запись боя", "", "Видео (*.mp4 *.mkv *.mov *.avi *.webm)"
        )
        if path:
            self.video(Path(path))

    def emulator(self):
        self.disarm()
        d = DeviceDialog(self)
        if d.exec() == QDialog.DialogCode.Accepted and d.serial.currentData():
            self.start_stream(Stream(serial=d.serial.currentData()))

    def bluestacks(self):
        self.setWindowTitle("Arena Pilot   •   BlueStacks 1.10.0")
        self.start_stream(Stream(blue=True))

    def show_cards(self):
        self.disarm()
        CardGuide(self).exec()

    def show_experience(self):
        self.disarm()
        ExperienceDialog(self, self.memory).exec()
        self.experience.setText(f"Опыт · {self.memory.count}" if self.memory.count else "Опыт")

    def arm(self):
        if not self.live or not self.stream or not self.stream.isRunning():
            return
        answer = QMessageBox.warning(
            self,
            "Автоигра на один бой",
            "Supercell запрещает ботов и может навсегда заблокировать аккаунт.\n\n"
            "Включайте только там, где автоматизация разрешена. Бот может ошибаться. "
            "Он будет перетаскивать карты на выбранном эмуляторе. Поиск матча не запускается.\n\n"
            "F8 останавливает ввод. Включить управление?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes and self.stream.isRunning() and self.auto.isEnabled():
            self.stream.disarmed = threading.Event()
            self.auto.setEnabled(False)
            self.status.setText("Управление включено")

    def hotkey(self):
        if (
            self.live
            and self.stream
            and os.name == "nt"
            and ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000
        ):
            self.halt()

    def halt(self):
        if self.stream:
            self.stream.stop()
            self.auto.setEnabled(False)
            self.live_label.setText("Остановлено")
            self.status.setText("Остановлено  •  ввод отключён")
            self.pause.setText("Повторить")
            self.dash.mode = "Остановлено"
            self.dash.update()

    def enroll(self):
        if self.dash.snapshot is None or not self.stream:
            return
        self.disarm()
        active = not self.stream.pause
        self.stream.pause = True
        try:
            d = SampleDialog(self, self.dash.snapshot)
            d.exec()
            if d.changed:
                self.stream.reload_profile = True
                self.status.setText("Профиль обновлён")
        except ValueError as exc:
            QMessageBox.warning(self, "Профиль", str(exc))
        finally:
            self.stream.pause = not active

    def save(self):
        self.disarm()
        if not self.records:
            return
        p, _ = QFileDialog.getSaveFileName(self, "Сохранить отчёт", "arena-pilot.json", "JSON (*.json)")
        if p:
            try:
                report(p, self.records)
            except Exception as exc:
                QMessageBox.warning(self, "Отчёт", str(exc))

    def guide(self):
        self.disarm()
        QMessageBox.information(
            self,
            "Arena Pilot",
            "Откройте запись с вертикальным экраном игры целиком. "
            "Пробел ставит видео на паузу. При перемотке история собирается заново.\n\n"
            "Зелёная цель означает совет сыграть сейчас, голубая — вариант на будущее. "
            "Клетки считаются с 1 слева сверху. Вес карты — относительная оценка хода, а не шанс победы. "
            "≈ означает оценку по видимым признакам. Противник может тратить больше или меньше, чем удалось заметить.\n\n"
            "Для эмулятора включите ADB и вручную откройте обычный бой 1 на 1. Выберите устройство. "
            "По умолчанию работает наблюдение. Автоигра требует отдельного включения. F8 — стоп.\n\n"
            "Базовая модель — Buttercup by B). Справочник открывается кнопкой «Карты». "
            "Нейросеть учитывает руку, эликсир и шесть последних ходов каждой стороны. "
            "В «Цикл и HP» прогноз состава означает возможную карту в колоде соперника. "
            "Она может не быть в руке. Прогноз не добавляется в список замеченных карт. "
            "Личный опыт учитывает только подтверждённые ходы бота. Оставьте экран результата на пару секунд. "
            "В разделе «Опыт» можно посмотреть оценки, отменить бой или отключить обучение.\n\n"
            "Supercell запрещает ботов, возможна блокировка. Приложение не связано с Supercell.\n"
            "Модель — Buttercup by B)   •   Зрение — PBatch23888",
        )

    def closeEvent(self, event):
        self.shutdown()
        event.accept()


def create_app():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    app.setApplicationName("Arena Pilot")
    return app
