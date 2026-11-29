import tomllib
from pathlib import Path

import pytest

from telltale import charts, theme
from telltale.report.render import simple_page

ROOT = Path(__file__).resolve().parents[1]

AA_TEXT = [
    (theme.MUTED, theme.PAPER),
    (theme.INK, theme.PAPER),
    (theme.PAPER, theme.INK),
    (theme.SENSOR, theme.SENSOR_TINT),
    (theme.SENSOR, theme.PAPER),
    (theme.PHYSICAL, theme.PHYSICAL_TINT),
    (theme.PHYSICAL, theme.PAPER),
    (theme.SOURCE_INK, theme.SOURCE_TINT),
]


@pytest.mark.parametrize(("fg", "bg"), AA_TEXT)
def test_text_pairs_meet_wcag_aa(fg, bg):
    assert theme.contrast(fg, bg) >= 4.5, (fg, bg)


def test_verdict_is_not_colour_alone():
    s, p = theme.verdict_html("sensor"), theme.verdict_html("physical")
    assert "SENSOR FAULT" in s and "PHYSICAL SHIFT" in p
    assert "<path" in s and "<circle" in p  # diamond vs ring


def test_app_theme_and_dossier_share_tokens():
    cfg = tomllib.loads((ROOT / ".streamlit/config.toml").read_text())["theme"]
    assert cfg["backgroundColor"] == theme.PAPER
    assert cfg["textColor"] == theme.INK
    assert cfg["primaryColor"] == theme.PHYSICAL
    page = simple_page("page.html.j2", title="t", content="", pages=[])
    for token in (theme.INK, theme.PAPER, theme.SENSOR, theme.PHYSICAL):
        assert token in page


def test_charts_use_the_tokens():
    assert charts._SENSOR == theme.SENSOR and charts._PHYSICAL == theme.PHYSICAL


def test_index_lists_verdict_shape_and_label_per_case():
    runs = [
        {
            "href": "r.html",
            "title": "T",
            "source": "synthetic",
            "summary": "s",
            "family": "sensor",
            "families": ["physical", "sensor"],
        }
    ]
    page = simple_page("index.html.j2", runs=runs, has_bench=False, pages=[])
    assert "SENSOR FAULT" in page and "PHYSICAL SHIFT" in page and "CASE 1" in page
    assert page.index("<b>T</b>") < page.index("CASE 1")  # title first, no eyebrow above it
