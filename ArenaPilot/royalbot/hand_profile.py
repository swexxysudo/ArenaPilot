"""Validated, local-only storage for user-labelled card descriptors.

One record is one 128-D numerical embedding. No screenshots, IDs or device
details are saved. The detector never mutates its own reference file.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
from typing import TYPE_CHECKING
import zipfile

import numpy as np

if TYPE_CHECKING:
    from .hand import HandDetector


DEFAULT_PROFILE = (
    Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "ArenaPilot" / "hand_profile.npz"
)
MAX_SAMPLES = 512
MAX_PER_VARIANT = 8
_MAX_BYTES = 512 * 1024
_VARIANTS = {"base", "evolution", "hero"}
_LOCK = threading.RLock()
_Row = tuple[str, str, np.ndarray]


def _validate_label(name: str, variant: str) -> None:
    from .hand import COSTS

    if not isinstance(name, str) or name not in COSTS:
        raise ValueError("Выберите карту из списка.")
    if not isinstance(variant, str) or variant not in _VARIANTS:
        raise ValueError("Выберите обычную карту, эволюцию или героя.")


def _read(path: Path) -> list[_Row]:
    """Accept only a small, well-formed NumPy archive with finite unit vectors."""
    try:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            return []
        if not (0 < size <= _MAX_BYTES):
            raise ValueError("Invalid archive length")
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if (
                len(entries) != 3
                or {f.filename for f in entries} != {"names.npy", "variants.npy", "vectors.npy"}
                or sum(f.file_size for f in entries) > _MAX_BYTES
            ):
                raise ValueError("Invalid archive")
        with np.load(path, allow_pickle=False) as data:
            names, variants, vectors = data["names"], data["variants"], data["vectors"]
        if (
            names.ndim != 1
            or names.dtype.kind != "U"
            or names.dtype.itemsize > 128
            or len(names) > MAX_SAMPLES
            or variants.shape != names.shape
            or variants.dtype.kind != "U"
            or variants.dtype.itemsize > 40
            or vectors.shape != (len(names), 128)
            or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=0.005)
        ):
            raise ValueError("Invalid profile data")
        entries = list(zip(names.tolist(), variants.tolist(), vectors))
        for name, variant, _ in entries:
            _validate_label(name, variant)
        return entries
    except Exception as exc:
        # zipfile, zlib, NumPy and the OS each have distinct format errors.
        # A broken optional profile must not prevent use of the bundled model.
        raise ValueError(
            f"Не удалось прочитать профиль карт {path.name}. "
            "Проверьте файл или переименуйте его для создания нового профиля."
        ) from exc


def _write(path: Path, rows: list[_Row]) -> None:
    temp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".hand-", delete=False) as file:
            temp = Path(file.name)
            np.savez_compressed(
                file,
                names=np.asarray([n for n, _, _ in rows], dtype="U32"),
                variants=np.asarray([v for _, v, _ in rows], dtype="U10"),
                vectors=np.asarray([e for _, _, e in rows], dtype=np.float32).reshape(-1, 128),
            )
            file.flush()
            os.fsync(file.fileno())
        _read(temp)  # Check the completed archive before replacing the old one.
        os.replace(temp, path)
    except OSError as exc:
        raise ValueError(f"Не удалось записать профиль карт в {path}.") from exc
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def list_samples(path: str | Path = DEFAULT_PROFILE) -> list[dict]:
    """Return display metadata only. Indexes change when records are removed."""
    with _LOCK:
        return [{"index": i, "name": n, "variant": v} for i, (n, v, _) in enumerate(_read(Path(path)))]


def add_sample(
    detector: HandDetector,
    frame: np.ndarray,
    slot: int,
    name: str,
    variant: str = "base",
    path: str | Path = DEFAULT_PROFILE,
) -> int:
    """Save a labelled example. Slots 0–3 are the hand, 4 is the preview."""
    _validate_label(name, variant)
    if not isinstance(slot, int) or isinstance(slot, bool) or slot not in range(5):
        raise ValueError("Выберите одну из четырёх карт или следующую карту.")
    if not isinstance(frame, np.ndarray) or frame.shape != (960, 540, 3) or frame.dtype != np.uint8:
        raise ValueError("Для обучения нужен кадр игры 540 × 960 в формате BGR.")
    vector = detector.describe(frame, slot)
    with _LOCK:
        target = Path(path)
        rows = _read(target)
        if len(rows) >= MAX_SAMPLES:
            raise ValueError(f"Профиль заполнен. Удалите один из {MAX_SAMPLES} образцов.")
        if sum((n, v) == (name, variant) for n, v, _ in rows) >= MAX_PER_VARIANT:
            raise ValueError(f"Для этого варианта уже сохранено {MAX_PER_VARIANT} образцов.")
        for n, v, saved in rows:
            if float(saved @ vector) > 0.997:
                if n == name and v == variant:
                    raise ValueError("Почти такой же образец уже есть. Выберите другой кадр.")
                raise ValueError(f"Похожий образец уже подписан как {n}. Сначала проверьте его.")
        rows.append((name, variant, vector))
        _write(target, rows)
        return len(rows) - 1


def remove_sample(index: int, path: str | Path = DEFAULT_PROFILE) -> None:
    """Remove one user sample by zero-based index. Bundled records are untouched."""
    with _LOCK:
        target = Path(path)
        rows = _read(target)
        if not isinstance(index, int) or isinstance(index, bool) or index not in range(len(rows)):
            raise ValueError("Выберите сохранённый образец из списка.")
        rows.pop(index)
        _write(target, rows)
