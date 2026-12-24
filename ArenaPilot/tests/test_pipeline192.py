import sys
from unittest.mock import Mock

import pytest

import analyze
from training import get_replays16, prepare16


@pytest.mark.parametrize("fps", ["-1", "nan", "inf", "0"])
def test_invalid_cli_rate_is_rejected_before_opening_video(monkeypatch, fps):
    monkeypatch.setattr(sys, "argv", ["analyze.py", "--fps", fps])
    with pytest.raises(SystemExit) as exc:
        analyze.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("side", [0, 1])
def test_one_team_leaves_blank_enemy_history(side):
    events = b"".join(prepare16.PACK.pack(i * 5, side, i % 8 + 1, 4, 17) for i in range(16))
    decks = bytes(range(1, 9)) * 2
    rows, counts = prepare16.encode([(bytes(32), side, decks, events)])
    assert len(rows) == 16 and counts[0] == 1
    assert not rows[:, 12:18].any() and rows[-1, 6] == 7


def test_empty_input_preserves_previous_info(monkeypatch, tmp_path):
    previous = tmp_path / "info.json"
    previous.write_text("unchanged")
    monkeypatch.setattr(sys, "argv", ["prepare16.py", str(tmp_path), str(tmp_path)])
    with pytest.raises(SystemExit):
        prepare16.main()
    assert previous.read_text() == "unchanged"


def test_download_does_not_report_invalid_file_as_success(monkeypatch, tmp_path):
    request = Mock()
    request.return_value.read.return_value = b"incomplete"
    monkeypatch.setattr(get_replays16.urllib.request, "urlopen", request)
    monkeypatch.setattr(get_replays16.time, "sleep", lambda _: None)
    dest = tmp_path / "part.parquet"
    with pytest.raises(ValueError, match="checksum"):
        get_replays16.download(("unused", dest, "0" * 64))
    assert request.call_count == 5 and not dest.exists()
