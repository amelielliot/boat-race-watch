from types import SimpleNamespace

import pytest

from boat_watch.data import DataError, _fetch_official_odds_html, parse_exacta_odds, parse_trifecta_odds


def test_parse_six_block_table():
    rows = []
    for second_index in range(5):
        second_by_first = []
        for first in range(1, 7):
            seconds = [n for n in range(1, 7) if n != first]
            second = seconds[second_index]
            thirds = [n for n in range(1, 7) if n not in {first, second}]
            second_by_first.append((second, thirds))
        for third_index in range(4):
            cells = []
            for first, (second, thirds) in enumerate(second_by_first, start=1):
                cells.extend([str(second), str(thirds[third_index]), f"{first + second + thirds[third_index]}.1"])
            rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>")
    html = "<table>" + "".join(rows) + "</table>"
    odds = parse_trifecta_odds(html)
    assert len(odds) == 120
    assert odds["1-2-3"] == 6.1


def test_parse_exacta_six_block_table():
    rows = []
    for second_index in range(5):
        cells = []
        for first in range(1, 7):
            seconds = [n for n in range(1, 7) if n != first]
            second = seconds[second_index]
            cells.extend([str(second), f"{first + second}.1"])
        rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>")
    html = "<table><tbody>" + "".join(rows) + "</tbody></table>"

    odds = parse_exacta_odds(html)

    assert len(odds) == 30
    assert odds["1-2"] == 3.1
    assert odds["6-5"] == 11.1


def test_fetch_official_odds_html_uses_curl(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout="<html>ok</html>", stderr="")

    monkeypatch.setattr("boat_watch.data.subprocess.run", fake_run)

    html = _fetch_official_odds_html(
        "https://example.test/odds3t",
        {"rno": 3, "jcd": "07", "hd": "20261204"},
    )

    assert html == "<html>ok</html>"
    assert captured["command"][-1] == "https://example.test/odds3t?rno=3&jcd=07&hd=20261204"
    assert "--max-time" in captured["command"]
    assert "shell" not in captured["kwargs"]


def test_fetch_official_odds_html_reports_curl_failure(monkeypatch):
    monkeypatch.setattr(
        "boat_watch.data.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=22, stdout="", stderr="HTTP 403"),
    )

    with pytest.raises(DataError, match="curl終了コード22"):
        _fetch_official_odds_html("https://example.test/odds3t", {"rno": 1})
