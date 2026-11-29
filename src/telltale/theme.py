"""Design tokens and shared CSS: the single source for the dossier pages, the app and the charts.

Identity: an incident docket. Ink header, paper ground, numbered exhibits. Sensor vs physical is
never told by colour alone: each verdict also has its own drawn shape (diamond vs ring).
"""

from __future__ import annotations

INK = "#101828"
PAPER = "#fafaf7"
SURFACE = "#ffffff"
LINE = "#d0d5dd"
MUTED = "#475467"  # 7.2:1 on PAPER
SENSOR = "#b42318"
SENSOR_TINT = "#fee4e2"
PHYSICAL = "#175cd3"
PHYSICAL_TINT = "#dde8ff"
SOURCE_TINT = "#fef0c7"  # the provenance chip
SOURCE_INK = "#7a2e0e"
HEALTHY = "#067647"
BAND = "rgba(71,84,103,0.22)"
# Chart series stay neutral so sensor red and physical blue keep their meaning.
SERIES = {
    "v_front": INK,
    "v_rear": "#475467",
    "v_gps": "#7c8798",
    "p_brake": "#475467",
    "T_disc": "#b54708",
}

SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace'

# Drawn verdict shapes (one stroke weight): solid diamond = sensor, ring = physical.
GLYPH_SENSOR = (
    '<svg class="shape" viewBox="0 0 16 16" aria-hidden="true">'
    '<path d="M8 1.5 14.5 8 8 14.5 1.5 8Z" fill="currentColor"/></svg>'
)
GLYPH_PHYSICAL = (
    '<svg class="shape" viewBox="0 0 16 16" aria-hidden="true">'
    '<circle cx="8" cy="8" r="5.6" fill="none" stroke="currentColor" stroke-width="2.4"/></svg>'
)


def verdict_label(family: str) -> str:
    return "SENSOR FAULT" if family == "sensor" else "PHYSICAL SHIFT"


def verdict_html(family: str) -> str:
    """Badge with shape and words, so the verdict survives greyscale and colour blindness."""
    glyph = GLYPH_SENSOR if family == "sensor" else GLYPH_PHYSICAL
    return f'<span class="verdict {family}">{glyph}{verdict_label(family)}</span>'


def luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    c = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(fg: str, bg: str) -> float:
    a, b = sorted((luminance(fg), luminance(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def css() -> str:
    """Root variables plus the components both the dossier and the app use."""
    return f"""
:root{{color-scheme:light;--ink:{INK};--paper:{PAPER};--surface:{SURFACE};--line:{LINE};
--muted:{MUTED};--sensor:{SENSOR};--sensor-tint:{SENSOR_TINT};--phys:{PHYSICAL};
--phys-tint:{PHYSICAL_TINT};--src:{SOURCE_TINT};--src-ink:{SOURCE_INK};--sans:{SANS};--mono:{MONO};
--s1:4px;--s2:8px;--s3:16px;--s4:24px;--s5:40px}}
::selection{{background:{INK};color:{PAPER}}}
:focus-visible{{outline:3px solid {PHYSICAL};outline-offset:2px}}
.mono,.exid,.badge,.verdict,code{{font-family:var(--mono);font-variant-numeric:tabular-nums}}
.shape{{width:.9em;height:.9em;flex:none}}
.verdict{{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;font-weight:700;
letter-spacing:.04em;font-size:.8rem;border:2px solid currentColor}}
.verdict.sensor{{color:var(--sensor);background:var(--sensor-tint)}}
.verdict.physical{{color:var(--phys);background:var(--phys-tint)}}
.badge{{display:inline-block;padding:2px 8px;font-size:.78rem;background:var(--src);
color:var(--src-ink);border:1px solid var(--src-ink)}}
.exid{{font-size:.78rem;color:var(--muted);letter-spacing:.06em}}
.rule2{{border:0;border-top:3px double var(--ink);margin:var(--s2) 0 var(--s3)}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}
"""


def app_css() -> str:
    """Streamlit-only overrides: hide the stock nav, square the controls, docket headings."""
    return f"""
[data-testid=stSidebar],[data-testid=stSidebarCollapsedControl],[data-testid=stHeader]{{display:none}}
.stApp{{background:{PAPER}}}
.block-container{{max-width:960px;padding:0 16px 48px}}
h1{{font-size:1.6rem!important;line-height:1.2;padding-top:0!important}}
.bar{{background:{INK};color:{PAPER};padding:12px 16px;margin:0 -16px 16px;
font:700 .85rem {SANS};letter-spacing:.16em;text-transform:uppercase}}
.ex-head{{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:8px 0}}
.headline{{font-size:1.2rem;font-weight:700;line-height:1.3;margin:8px 0 16px}}
.case{{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:8px 0}}
.muted{{color:{MUTED}}}
.stButton>button{{border-radius:0;border:2px solid {INK};font-weight:600;min-height:44px}}
.stButton>button:hover{{border-color:{PHYSICAL};color:{PHYSICAL}}}
[data-testid=stAlert]{{border-radius:0;border:1px solid {INK}}}
.appnav{{display:flex;gap:8px;margin:0 0 16px}}
.appnav a{{padding:10px 14px;min-height:44px;font-weight:600;text-decoration:none;color:{INK};
border:2px solid {INK}}}
.appnav a[aria-current=page]{{background:{INK};color:{PAPER}}}
"""
