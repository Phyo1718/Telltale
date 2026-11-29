---
name: Telltale
description: An incident docket for telemetry forensics: numbered exhibits, a finding, a verdict, a cited rule.
colors:
  docket-ink: "#101828"
  paper: "#fafaf7"
  surface: "#ffffff"
  rule-grey: "#d0d5dd"
  ink-muted: "#475467"
  sensor-red: "#b42318"
  sensor-tint: "#fee4e2"
  physical-blue: "#175cd3"
  physical-tint: "#dde8ff"
  provenance-amber: "#fef0c7"
  provenance-ink: "#7a2e0e"
  healthy-green: "#067647"
typography:
  body:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.55
  headline:
    fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
    fontSize: "1.6rem"
    fontWeight: 700
    lineHeight: 1.2
  label:
    fontFamily: "ui-monospace, 'SF Mono', Menlo, Consolas, monospace"
    fontSize: "0.78rem"
    fontWeight: 600
    letterSpacing: "0.06em"
rounded:
  none: "0px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "16px"
  lg: "24px"
  xl: "40px"
components:
  verdict-sensor:
    backgroundColor: "{colors.sensor-tint}"
    textColor: "{colors.sensor-red}"
    rounded: "{rounded.none}"
    padding: "3px 10px"
  verdict-physical:
    backgroundColor: "{colors.physical-tint}"
    textColor: "{colors.physical-blue}"
    rounded: "{rounded.none}"
    padding: "3px 10px"
  source-badge:
    backgroundColor: "{colors.provenance-amber}"
    textColor: "{colors.provenance-ink}"
    rounded: "{rounded.none}"
    padding: "2px 8px"
  exhibit:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.docket-ink}"
    rounded: "{rounded.none}"
    padding: "16px"
---

# Design System: Telltale

## Overview

**Creative North Star: "The Incident Docket"**

Every flagged window is an exhibit with a number, a finding and the rule it cites, the way an investigation report files evidence. The look is a calm, ruled, grey-ink record: an ink case bar, paper ground, square-cornered exhibits, tabular mono for ids, times and channels. It is built to be read in under a minute on a phone and defended line by line on a laptop.

It is deliberately not a dashboard: no metric cards, no gradients, no decoration. The only colour with a job is the verdict, and the verdict is never carried by colour alone.

**Key Characteristics:**
- Ink bar, paper ground, hairline and double rules.
- Square corners everywhere; borders, not shadows.
- Verdict = shape + words + colour (diamond/red for sensor, ring/blue for physical).
- Provenance (`source: synthetic | real`) is always a visible amber chip.

## Colors

A cool ink-and-paper neutral base with exactly two semantic hues.

### Primary
- **Docket Ink** (#101828): case bar, text, exhibit borders, double rules, the chart's lead series (`v_front`).

### Secondary
- **Sensor Red** (#b42318) on **Sensor Tint** (#fee4e2): the sensor-fault verdict and its flagged chart windows.
- **Physical Blue** (#175cd3) on **Physical Tint** (#dde8ff): the physical-shift verdict, links and focus rings.

### Neutral
- **Paper** (#fafaf7): page ground. **Surface** (#ffffff): exhibits and charts. **Rule Grey** (#d0d5dd): hairlines. **Ink Muted** (#475467): secondary text (7.3:1 on paper).
- **Provenance Amber** (#fef0c7) with **Provenance Ink** (#7a2e0e): the source chip only.
- **Healthy Green** (#067647): SHAP bars pushing toward the verdict.

### Named Rules
**The Verdict Owns Red and Blue Rule.** Sensor red and physical blue appear only on verdicts and the windows they flag. Chart series stay neutral greys (and one amber for disc temperature) so the two hues keep their meaning.
**The Never-Colour-Alone Rule.** Every verdict also carries its drawn shape and its words. Text pairs meet WCAG AA (checked in `tests/test_theme.py`).

## Typography

**Display / Body Font:** system UI sans (system-ui, Segoe UI, Roboto). **Label/Mono Font:** ui-monospace (SF Mono, Menlo, Consolas).

**Character:** plain and workmanlike; the mono carries measurement (ids, windows, channels) with tabular figures. No webfonts, so every page stays a single offline file.

### Hierarchy
- **Headline** (700, 1.6rem, 1.2): page and exhibit titles, balanced wrapping.
- **Title** (700, 1.2rem, 1.3): the exhibit finding sentence.
- **Body** (400, 16px, 1.55): prose capped at 72ch.
- **Label** (600, 0.72-0.8rem, +0.06-0.1em, uppercase for table heads): EX ids, table headers, badges.

### Named Rules
**The Mono Is For Measurement Rule.** Mono is used for ids, times, channels and badges, never as a "technical" costume on prose.

## Layout

Single column, max 960px, 16px side gutter, spacing steps 4/8/16/24/40. Exhibits stack; the finding table collapses to labelled rows under 620px. Charts run full width with drag disabled so one-finger scroll works on a phone. The app has a fixed-height case bar and a two-link nav; the Streamlit sidebar is hidden.

## Elevation & Depth

Flat. Depth is a 1px ink border on exhibits and a double rule under titles. The only shadow is a soft 2px/10px lift on a hovered docket entry.

### Named Rules
**The Border-Not-Shadow Rule.** Containers are defined by an ink or grey border; no resting shadows, no hard offset shadows.

## Shapes

Square corners (0px) on exhibits, badges, buttons and nav links. Verdict shapes are a solid diamond (sensor) and a 2.4px ring (physical), drawn in SVG at one stroke weight.

## Components

### Buttons
- **Shape:** square, 2px ink border, min height 44px, weight 600.
- **Hover:** border and text shift to physical blue. **Focus:** 3px physical-blue outline, 2px offset.

### Verdict badge
Inline-flex, shape glyph then uppercase label, 2px currentColor border on the tint. Always both parts.

### Source chip
Amber chip, mono, `source: synthetic` or `source: real`, on every run and case.

### Exhibit
White surface, 1px ink border, 16px padding. Header row: `EX-n`, verdict badge, window in seconds. Then the finding sentence, the Finding / Verdict / Cited rule table, and the evidence chart.

### Navigation
Dossier: ink bar with underlined paper-coloured links. App: ink bar plus two bordered links, the current page filled ink.

## Do's and Don'ts

### Do:
- **Do** pair every verdict colour with its shape and words.
- **Do** show `source:` on every run, and "real signals, injected faults" for real data.
- **Do** keep pages single offline files: no CDN, no webfont, no external URL.
- **Do** read all colours from `src/telltale/theme.py`; the Streamlit theme in `.streamlit/config.toml` mirrors it (a test checks).

### Don't:
- **Don't** use red or blue for anything but verdicts and their windows.
- **Don't** add metric-card grids, gradients, glass, or resting shadows.
- **Don't** round corners or add side-stripe borders to exhibits.
- **Don't** use emoji or Unicode glyphs as icons; draw SVG.
