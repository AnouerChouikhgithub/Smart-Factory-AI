"""Build the Smart Factory AI presentation (16:9, 13 slides, editable).

Content is fixed text that mirrors the audited project numbers; every figure is
read from ``results/`` at build time. Speaker notes come from ``narration.py``,
the same module that drives the script and the audio, so the three cannot drift.

Run the chart renderer first:

    .venv/Scripts/python.exe presentation/build/build_charts.py
    .venv/Scripts/python.exe presentation/build/build_presentation.py

Timing XML order follows the CT_Slide schema: cSld, clrMapOvr, transition,
timing. ``add_transition`` is therefore always called before ``add_timing``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import narration  # noqa: E402  (local build module)

ROOT = Path(__file__).resolve().parents[2]
PRES = ROOT / "presentation"
ASSETS = PRES / "assets"
OUT = PRES / "Smart_Factory_AI_Presentation.pptx"

# --------------------------------------------------------------------------- #
# Design system
# --------------------------------------------------------------------------- #
NAVY = RGBColor(0x10, 0x18, 0x27)
STEEL = RGBColor(0x17, 0x26, 0x3B)
CYAN = RGBColor(0x00, 0xC2, 0xD1)
ORANGE = RGBColor(0xFF, 0x9F, 0x43)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0xCB, 0xD5, 0xE1)
DIM = RGBColor(0x7C, 0x8D, 0xA6)
RULE = RGBColor(0x2A, 0x3B, 0x52)
FONT = "Segoe UI"
FONT_SEMI = "Segoe UI Semibold"

W, H = 13.333, 7.5
ML, MR = 0.85, 12.483
CW = MR - ML
TOTAL_SLIDES = 13
DECK_TITLE = "Smart Factory AI — Predictive Maintenance & Temperature Forecasting"


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
def _no_line(shape) -> None:
    shape.line.fill.background()


def _alpha_fill(shape, pct: int) -> None:
    """Set the transparency of a solid fill (pct = opacity percent 0-100)."""
    srgb = shape.fill.fore_color._xFill.find(qn("a:srgbClr"))
    if srgb is not None:
        for old in srgb.findall(qn("a:alpha")):
            srgb.remove(old)
        srgb.append(parse_xml(f'<a:alpha {nsdecls("a")} val="{int(pct * 1000)}"/>'))


def rect(slide, x, y, w, h, fill=None, line=None, lw=1.0, shape=MSO_SHAPE.RECTANGLE,
         alpha=100, radius=None, dash=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.shadow.inherit = False
    if radius is not None:
        s.adjustments[0] = radius
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
        if alpha < 100:
            _alpha_fill(s, alpha)
    if line is None:
        _no_line(s)
    else:
        s.line.color.rgb = line
        s.line.width = Pt(lw)
        if dash is not None:
            s.line.dash_style = dash
    s.text_frame.word_wrap = True
    for attr in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(s.text_frame, attr, 0)
    return s


def text(slide, x, y, w, h, body, size=12, color=GREY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, line_spacing=1.16, letter=None, italic=False, font=FONT,
         space_after=0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for attr in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, attr, 0)
    tf.vertical_anchor = anchor
    for i, ln in enumerate(body.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        if space_after:
            p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = ln
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
        if letter:
            r.font._rPr.set("spc", str(int(letter * 100)))
    return tb


def shape_text(shape, body, size=10, color=WHITE, bold=False, align=PP_ALIGN.CENTER,
               anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.05):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    for i, ln in enumerate(body.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = ln
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color


def line(slide, x1, y1, x2, y2, color=RULE, lw=0.75, alpha=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                   Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(lw)
    return c


def chip(slide, x, y, w, h, label, color=CYAN, size=9.5, filled=False, bold=True):
    s = rect(slide, x, y, w, h, fill=color if filled else None, line=color, lw=1.0,
             shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    shape_text(s, label, size=size, color=NAVY if filled else color, bold=bold)
    return s


def cover_picture(slide, path, x=0, y=0, w=W, h=H, alt=""):
    from PIL import Image

    iw, ih = Image.open(path).size
    src_ar, dst_ar = iw / ih, w / h
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    if src_ar > dst_ar:
        crop = (1 - dst_ar / src_ar) / 2
        pic.crop_left = crop
        pic.crop_right = crop
    elif src_ar < dst_ar:
        crop = (1 - src_ar / dst_ar) / 2
        pic.crop_top = crop
        pic.crop_bottom = crop
    if alt:
        pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def gradient_veil(slide, x, y, w, h, stops, angle=0.0):
    """stops: [(pos_pct, RGBColor, opacity_pct), ...]"""
    s = rect(slide, x, y, w, h)
    spPr = s._element.spPr
    for tag in ("a:solidFill", "a:gradFill", "a:noFill", "a:blipFill", "a:pattFill", "a:grpFill"):
        for el in spPr.findall(qn(tag)):
            spPr.remove(el)
    gs = "".join(
        f'<a:gs pos="{int(pos * 1000)}"><a:srgbClr val="{str(col)}"><a:alpha val="{int(op * 1000)}"/>'
        f"</a:srgbClr></a:gs>"
        for pos, col, op in stops
    )
    xml = (f'<a:gradFill {nsdecls("a")} rotWithShape="1"><a:gsLst>{gs}</a:gsLst>'
           f'<a:lin ang="{int(angle * 60000)}" scaled="1"/></a:gradFill>')
    grad = parse_xml(xml)
    ln = spPr.find(qn("a:ln"))
    if ln is not None:
        ln.addprevious(grad)
    else:
        spPr.append(grad)
    return s


def picture(slide, path, x, y, w, h=None, alt=""):
    if h is None:
        from PIL import Image

        iw, ih = Image.open(path).size
        h = w * ih / iw
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    if alt:
        pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


# --------------------------------------------------------------------------- #
# Slide chrome
# --------------------------------------------------------------------------- #
def header(slide, number, kicker, title, title_w=None, title_h=1.0, size=30):
    """Kicker line + title; returns the ids to animate."""
    dash = rect(slide, ML, 0.50, 0.30, 0.045, fill=CYAN)
    k = text(slide, ML + 0.42, 0.415, 9.0, 0.24, kicker.upper(), size=9.5, color=CYAN,
             letter=2.2, bold=True)
    t = text(slide, ML, 0.78, title_w or CW, title_h, title, size=size, color=WHITE, bold=True,
             line_spacing=1.06, font=FONT_SEMI)
    _ = number
    return [dash.shape_id, k.shape_id, t.shape_id]


def footer(slide, number):
    line(slide, ML, 6.98, MR, 6.98, color=RULE, lw=0.75)
    text(slide, ML, 7.06, 9.2, 0.22, DECK_TITLE, size=9, color=DIM)
    text(slide, MR - 1.0, 7.06, 1.0, 0.22, f"{number:02d} / {TOTAL_SLIDES}", size=9, color=DIM,
         align=PP_ALIGN.RIGHT)


def notes(slide, body):
    slide.notes_slide.notes_text_frame.text = body


def note_for(n: int) -> str:
    return narration.notes_text(next(s for s in narration.SLIDES if s["n"] == n))


# --------------------------------------------------------------------------- #
# Timing (entrance animations) and transitions
# --------------------------------------------------------------------------- #
# presetID / presetSubtype are UI metadata; the filter string is what PowerPoint
# actually plays. "appear" has no animEffect node at all: visibility only.
EFFECTS = {
    "fade": ("10", "0", "fade"),
    "wipeUp": ("22", "4", "wipe(up)"),
    "wipeLeft": ("22", "2", "wipe(left)"),
    "appear": ("1", "0", None),
}


def add_timing(slide, groups):
    """groups: [(auto_start, [shape_id, ...], effect, duration_ms), ...].

    ``auto_start`` plays the group after the previous one without a click;
    otherwise the group waits for the presenter. Items inside one group always
    play together (withEffect), so a group is one readable beat.
    """
    main = slide._element
    cid = [2]

    def nid():
        cid[0] += 1
        return cid[0]

    click_groups = []
    for auto, ids, effect, dur in groups:
        if not ids:
            continue
        preset, subtype, filt = EFFECTS[effect]
        gid = nid()
        delay = "0" if auto else "indefinite"
        effects = []
        for k, sid in enumerate(ids):
            eid, sid1, sid2 = nid(), nid(), nid()
            ntype = "afterEffect" if k == 0 else "withEffect"
            anim = ""
            if filt:
                anim = (f'<p:animEffect transition="in" filter="{filt}"><p:cBhvr>'
                        f'<p:cTn id="{sid2}" dur="{dur}"/><p:tgtEl><p:spTgt spid="{sid}"/>'
                        f"</p:tgtEl></p:cBhvr></p:animEffect>")
            effects.append(
                f'<p:par><p:cTn id="{eid}" presetID="{preset}" presetClass="entr" '
                f'presetSubtype="{subtype}" fill="hold" grpId="0" nodeType="{ntype}">'
                f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:set><p:cBhvr><p:cTn id="{sid1}" dur="1" fill="hold">'
                f'<p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
                f'<p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl><p:attrNameLst>'
                f'<p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
                f'<p:to><p:strVal val="visible"/></p:to></p:set>{anim}'
                f"</p:childTnLst></p:cTn></p:par>"
            )
        click_groups.append(
            f'<p:par><p:cTn id="{gid}" fill="hold"><p:stCondLst><p:cond delay="{delay}"/>'
            f'</p:stCondLst><p:childTnLst>{"".join(effects)}</p:childTnLst></p:cTn></p:par>'
        )

    timing = parse_xml(
        f'<p:timing {nsdecls("p", "a")}><p:tnLst><p:par><p:cTn id="1" dur="indefinite" '
        f'restart="never" nodeType="tmRoot"><p:childTnLst><p:seq concurrent="1" nextAc="seek">'
        f'<p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
        f'{"".join(click_groups)}</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" '
        f'delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst><p:nextCondLst>'
        f'<p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond>'
        f"</p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>"
    )
    main.append(timing)


def add_transition(slide, kind="fade"):
    """kind: 'fade' | 'wipe' (vertical reveal, used at module boundaries)."""
    inner = '<p:fade/>' if kind == "fade" else '<p:wipe dir="u"/>'
    tr = parse_xml(f'<p:transition {nsdecls("p")} spd="med">{inner}</p:transition>')
    slide._element.append(tr)


# --------------------------------------------------------------------------- #
# Numeric content, read from the artifacts
# --------------------------------------------------------------------------- #
def load_json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load_csv(rel):
    with open(ROOT / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


ANN = load_json("results/ann/final_evaluation.json")
ANN_TEST = ANN["test_metrics"]
ANN_CM = ANN_TEST["confusion_matrix"]
ANN_AT_05 = ANN["test_metrics_at_0_5"]
SELECTED = ANN["selected_configuration"]
THRESH = ANN["decision_threshold"]
DEMO = load_json("results/ann/validation_prediction.json")
RNN_COMP = load_json("results/rnn/model_comparison.json")["comparison"]
RNN_WIN = load_json("results/rnn/window_experiments.json")
RNN_COMMON = load_json("results/rnn/common_target_window_experiments.json")
DATASET = load_json("results/ann/dataset_overview.json")
SPLITS = load_json("results/ann/splits_overview.json")
WINDOWING = load_json("results/rnn/windowing_metadata.json")
RUNS = load_csv("results/ann/ann_experiments.csv")
IMBALANCE = {r["strategy"]: r for r in load_json("results/ann/imbalance_strategy.json")["comparison"]}

N_FAIL = DATASET["target_distribution"]["1"]
N_TOTAL = DATASET["n_samples"]
MAE = {c["model"]: c["test_mae_celsius"] for c in RNN_COMP}
RUN_F1 = {(r["architecture"], round(float(r["learning_rate"]), 5)): float(r["val_f1"]) for r in RUNS}
PARAMS = {r["architecture"]: int(r["n_parameters"]) for r in RUNS}
LR_LIST = [0.01, 0.001, 0.0001]
LSTM_GAIN = (1 - MAE["LSTM"] / MAE["Naive"]) * 100


def pct(v: float, nd=2) -> str:
    return f"{v * 100:.{nd}f} %"


# --------------------------------------------------------------------------- #
# Slide 1 — title
# --------------------------------------------------------------------------- #
def slide_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    cover_picture(s, ASSETS / "photography/cover_factory_hall.jpg",
                  alt="Industrial robot hall in low light, used as a decorative title background")
    gradient_veil(s, 0, 0, W, H, [(0, NAVY, 94), (52, NAVY, 62), (100, NAVY, 22)], angle=0)
    gradient_veil(s, 0, 4.3, W, 3.2, [(0, NAVY, 10), (100, NAVY, 92)], angle=90)

    rule = rect(s, ML, 1.92, 0.9, 0.055, fill=CYAN)
    kicker = text(s, ML, 1.24, 9.0, 0.3, "ACADEMIC PROJECT  ·  MACHINE LEARNING", size=10.5,
                  color=CYAN, letter=2.6, bold=True)
    title = text(s, ML, 2.22, 10.6, 1.15, "Smart Factory AI", size=60, color=WHITE, bold=True,
                 font=FONT_SEMI, line_spacing=0.98)
    sub = text(s, ML, 3.52, 9.6, 0.95, "Intelligent Predictive Maintenance\n& Temperature Forecasting",
               size=21, color=GREY, line_spacing=1.24)
    hair = rect(s, ML, 4.92, 3.2, 0.02, fill=RULE)
    who = text(s, ML, 5.14, 6.0, 0.32, "Anouer Chouikh", size=15, color=WHITE, bold=True)
    meta = text(s, ML, 5.52, 6.6, 0.62,
                "[Course name · course code]\n[Professor name]  ·  [Academic year]", size=10.5,
                color=DIM, line_spacing=1.5)
    tag = text(s, MR - 3.5, 6.62, 3.5, 0.24, "UCI AI4I 2020   ·   synthetic IoT series", size=9,
               color=GREY, align=PP_ALIGN.RIGHT)

    add_transition(s, "fade")
    add_timing(s, [
        (True, [rule.shape_id, kicker.shape_id], "wipeLeft", 380),
        (True, [title.shape_id], "fade", 520),
        (True, [sub.shape_id], "fade", 420),
        (True, [hair.shape_id, who.shape_id, meta.shape_id, tag.shape_id], "fade", 420),
    ])
    notes(s, note_for(1))
    return s


# --------------------------------------------------------------------------- #
# Slide 2 — problem and motivation
# --------------------------------------------------------------------------- #
def slide_problem(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    cover_picture(s, ASSETS / "photography/industrial_wear_detail.jpg", x=0, y=0, w=5.05, h=H,
                  alt="Close-up of worn industrial gears with orange rim light")
    gradient_veil(s, 4.2, 0, 2.6, H, [(0, NAVY, 0), (100, NAVY, 100)], angle=0)
    gradient_veil(s, 0, 6.30, 5.15, 1.20, [(0, NAVY, 0), (100, NAVY, 90)], angle=90)

    head = header(s, 2, "Context", "Unplanned downtime starts\nas a signal nobody watched",
                  title_w=6.9)

    blocks = []
    specs = [
        ("01", "Failures arrive without warning",
         "A tool wears, torque drifts, a bearing heats up. The line keeps\nrunning until the moment it stops."),
        ("02", "Temperature is the earliest symptom",
         "Process temperature moves before a fault is visible. Read as a\nsequence, it carries the trend a single reading hides."),
    ]
    for i, (num, title_txt, body) in enumerate(specs):
        y = 2.72 + i * 1.40
        n = text(s, 5.55, y - 0.04, 0.6, 0.4, num, size=13, color=CYAN, bold=True, letter=1.4)
        t = text(s, 6.18, y - 0.07, 6.1, 0.32, title_txt, size=15.5, color=WHITE, bold=True)
        b = text(s, 6.18, y + 0.34, 6.05, 0.72, body, size=12, color=GREY, line_spacing=1.34)
        blocks.append([n.shape_id, t.shape_id, b.shape_id])

    band = rect(s, 5.55, 5.62, 6.72, 0.46, fill=STEEL)
    shape_text(band, "A missed failure stops the line  ·  a false alarm costs an inspection",
               size=12, color=ORANGE, bold=True, align=PP_ALIGN.LEFT)
    band.text_frame.margin_left = Inches(0.22)

    q = text(s, 5.55, 6.36, 6.9, 0.32,
             "Can a model read the same history a technician reads — earlier?",
             size=13.5, color=CYAN, line_spacing=1.2)

    footer(s, 2)
    add_transition(s, "fade")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (False, blocks[0], "fade", 380),
        (False, blocks[1], "fade", 380),
        (False, [band.shape_id], "wipeUp", 420),
        (False, [q.shape_id], "fade", 420),
    ])
    notes(s, note_for(2))
    return s


# --------------------------------------------------------------------------- #
# Slide 3 — project overview, two branches
# --------------------------------------------------------------------------- #
def slide_overview(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 3, "The study", "Two independent experiments,\none shared discipline", title_w=9.4)

    steps = ["Data", "Preprocessing", "Model", "Evaluation"]
    flow_ids = []
    x = ML
    for i, st in enumerate(steps):
        c = chip(s, x, 2.50, 1.52, 0.46, st, color=GREY, size=10.5, bold=False)
        flow_ids.append(c.shape_id)
        if i < len(steps) - 1:
            a = text(s, x + 1.54, 2.50, 0.36, 0.46, "→", size=16, color=CYAN, anchor=MSO_ANCHOR.MIDDLE)
            flow_ids.append(a.shape_id)
        x += 1.90
    note = text(s, 8.72, 2.52, 3.76, 0.62, "the same four steps, applied twice —\nand one held-out test set, opened once",
                size=10.5, color=DIM, line_spacing=1.35, align=PP_ALIGN.RIGHT)

    cards = []
    specs = [
        (ML, CYAN, "MODULE A", "Predictive maintenance", "Artificial neural network", [
            "Tabular sensor records — one row per machine",
            "Binary classification: failure / no failure",
            "Real benchmark: AI4I 2020, 10,000 rows",
            "9 network configurations compared",
        ]),
        (7.04, ORANGE, "MODULE B", "Temperature forecasting", "Recurrent neural network", [
            "Sequential readings — one every 10 minutes",
            "Regression: the next temperature value",
            "Synthetic series — 6,000 readings",
            "4 forecasters compared",
        ]),
    ]
    for x, accent, mod, title_txt, tag, rows in specs:
        ids = []
        card = rect(s, x, 3.30, 5.44, 2.92, fill=STEEL)
        ids.append(card.shape_id)
        ids.append(rect(s, x, 3.30, 5.44, 0.05, fill=accent).shape_id)
        ids.append(text(s, x + 0.34, 3.52, 3.0, 0.24, mod, size=9.5, color=accent, bold=True,
                        letter=2.0).shape_id)
        ids.append(text(s, x + 0.34, 3.80, 4.7, 0.36, title_txt, size=19, color=WHITE, bold=True,
                        font=FONT_SEMI).shape_id)
        ids.append(text(s, x + 0.34, 4.20, 4.7, 0.26, tag.upper(), size=9.5, color=DIM,
                        letter=1.4).shape_id)
        for j, r in enumerate(rows):
            yy = 4.60 + j * 0.40
            dot = rect(s, x + 0.36, yy + 0.075, 0.08, 0.08, fill=accent, shape=MSO_SHAPE.OVAL)
            ids.append(dot.shape_id)
            ids.append(text(s, x + 0.58, yy, 4.6, 0.30, r, size=11.5, color=GREY).shape_id)
        cards.append(ids)

    warn = rect(s, ML, 6.38, CW, 0.40, fill=None, line=ORANGE, lw=1.0)
    shape_text(warn, "Separate studies — not one integrated system", size=11, color=ORANGE, bold=True)

    footer(s, 3)
    add_transition(s, "fade")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (True, flow_ids + [note.shape_id], "fade", 360),
        (False, cards[0], "fade", 380),
        (False, cards[1], "fade", 380),
        (False, [warn.shape_id], "wipeUp", 420),
    ])
    notes(s, note_for(3))
    return s


# --------------------------------------------------------------------------- #
# Slide 4 — ANN dataset and preparation pipeline
# --------------------------------------------------------------------------- #
def slide_ann_data(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 4, "Module A · Data", "A clean benchmark with\na 3.39 % failure rate", title_w=7.2)

    tiles = []
    data = [
        (f"{N_TOTAL:,}", "observations"),
        ("6", "usable predictors, from 14 columns"),
        (f"{N_FAIL}", "failures — 3.39 % of rows"),
        ("51", "failures in each held-out set"),
    ]
    for i, (big, small) in enumerate(data):
        x = ML + i * 2.98
        ids = []
        ids.append(rect(s, x, 1.90, 2.72, 1.02, fill=STEEL).shape_id)
        ids.append(text(s, x + 0.24, 2.02, 2.3, 0.46, big, size=22, color=CYAN, bold=True,
                        font=FONT_SEMI).shape_id)
        ids.append(text(s, x + 0.24, 2.58, 2.34, 0.28, small, size=10, color=GREY).shape_id)
        tiles.append(ids)

    ch = picture(s, ASSETS / "charts/chart_imbalance.png", ML, 3.18, 5.62,
                 alt="Bar chart: 9,661 healthy observations against 339 failures")
    cap = text(s, ML, 5.36, 5.62, 0.56,
               "9,661 healthy rows against 339 failures — the ratio that rules out\naccuracy as a model-selection metric.",
               size=10.5, color=DIM, line_spacing=1.4)

    pipe_head = [text(s, 6.98, 3.02, 4.0, 0.26, "PREPARATION PIPELINE", size=9.5, color=CYAN,
                      bold=True, letter=1.8).shape_id,
                 rect(s, 6.98, 3.30, 5.50, 0.015, fill=RULE).shape_id]
    step_groups = []
    steps = [
        ("Drop identifiers", "UDI and Product ID carry no physics"),
        ("Drop the 5 failure-mode flags", "TWF, HDF, PWF, OSF, RNF describe the answer"),
        ("Encode product type", "one-hot → 8 network inputs"),
        ("Scale on the training split", "fitted on 7,000 rows, applied to all"),
        ("Split 70 / 15 / 15, stratified", "51 failures in validation and in test"),
    ]
    for i, (main, sub) in enumerate(steps):
        y = 3.42 + i * 0.56
        num = rect(s, 6.98, y + 0.02, 0.26, 0.26, fill=None, line=CYAN, lw=0.9, shape=MSO_SHAPE.OVAL)
        shape_text(num, str(i + 1), size=9, color=CYAN, bold=True)
        step_groups.append([num.shape_id,
                            text(s, 7.36, y - 0.02, 5.1, 0.28, main, size=11.5, color=WHITE).shape_id,
                            text(s, 7.36, y + 0.24, 5.1, 0.26, sub, size=9.5, color=DIM).shape_id])

    band = rect(s, ML, 6.44, CW, 0.42, fill=STEEL)
    shape_text(band,
               f"Imbalance tested on validation F1 — none {IMBALANCE['none']['val_f1']:.4f}  ·  class weights "
               f"{IMBALANCE['class_weight']['val_f1']:.4f}  ·  oversampling "
               f"{IMBALANCE['random_oversampling']['val_f1']:.4f}  →  no augmentation shipped.",
               size=10.5, color=GREY, align=PP_ALIGN.LEFT)
    band.text_frame.margin_left = Inches(0.22)

    footer(s, 4)
    add_transition(s, "wipe")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (True, tiles[0] + tiles[1], "fade", 340),
        (True, tiles[2] + tiles[3], "fade", 340),
        (False, [ch.shape_id], "wipeUp", 520),
        (True, [cap.shape_id], "fade", 320),
        (False, pipe_head, "fade", 300),
        *[(True, g, "fade", 340) for g in step_groups],
        (False, [band.shape_id], "wipeUp", 420),
    ])
    notes(s, note_for(4))
    return s


# --------------------------------------------------------------------------- #
# Slide 5 — ANN architecture, nine runs, selection
# --------------------------------------------------------------------------- #
def slide_ann_arch(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 5, "Module A · Model", "Three capacities, three learning rates,\none selection rule",
                  title_w=8.6, size=28)

    col_groups = []
    cols = [
        (1.28, 8, 0.135, "8 inputs\n6 + Type"),
        (2.50, 6, 0.165, "Dense 64\nReLU"),
        (3.70, 5, 0.185, "Dense 32\nReLU"),
        (4.88, 1, 0.24, "sigmoid\noutput"),
    ]
    centres = []
    for cx, n, d, _ in cols:
        top, bottom = 2.02, 3.62
        ys = [bottom] if n == 1 else [top + i * (bottom - top) / (n - 1) for i in range(n)]
        centres.append([(cx, y) for y in ys])

    for a, b in zip(centres, centres[1:]):
        for (x1, y1) in a:
            for (x2, y2) in b:
                line(s, x1 + 0.06, y1, x2 - 0.06, y2, color=RGBColor(0x1E, 0x30, 0x49), lw=0.55)

    for (cx, n, d, label), pts in zip(cols, centres):
        group = []
        for (px, py) in pts:
            c = rect(s, px - d / 2, py - d / 2, d, d,
                     fill=CYAN if n in (8, 1) else STEEL,
                     line=CYAN if n in (8, 1) else RGBColor(0x3B, 0x62, 0x80), lw=0.8,
                     shape=MSO_SHAPE.OVAL)
            group.append(c.shape_id)
        group.append(text(s, cx - 0.9, 3.74, 1.80, 0.44, label, size=9.5, color=GREY,
                          align=PP_ALIGN.CENTER, line_spacing=1.3).shape_id)
        col_groups.append(group)

    chips_ids = []
    for i, (name, arch, col) in enumerate([("SMALL", "SMALL", GREY), ("MEDIUM", "MEDIUM", ORANGE),
                                          ("LARGE", "LARGE", GREY)]):
        c = chip(s, ML + i * 1.62, 4.32, 1.50, 0.36, f"{name} · {PARAMS[arch]:,}", color=col, size=9,
                 filled=(arch == "MEDIUM"))
        chips_ids.append(c.shape_id)

    run_note = text(s, ML, 4.80, 5.15, 0.30, "9 runs  ·  Adam  ·  batch 32  ·  early stopping (patience 15)",
                    size=9.5, color=DIM)

    grid_ids = []
    grid_ids.append(text(s, ML, 5.16, 5.3, 0.22, "VALIDATION F1 BY RUN — NINE CONFIGURATIONS",
                         size=9, color=CYAN, bold=True, letter=1.4).shape_id)
    for c, lr in enumerate(LR_LIST):
        grid_ids.append(text(s, 1.98 + c * 1.08, 5.38, 1.02, 0.20, f"lr {lr:g}",
                             size=9, color=DIM, align=PP_ALIGN.CENTER).shape_id)
    for r, arch in enumerate(["SMALL", "MEDIUM", "LARGE"]):
        y = 5.62 + r * 0.30
        grid_ids.append(text(s, ML, y + 0.03, 1.05, 0.22, f"{PARAMS[arch]:,}",
                             size=9, color=DIM).shape_id)
        for c, lr in enumerate(LR_LIST):
            f1 = RUN_F1.get((arch, lr))
            chosen = (arch == "MEDIUM" and lr == 0.01)
            cell = rect(s, 1.98 + c * 1.08, y, 1.02, 0.24,
                        fill=ORANGE if chosen else STEEL)
            shape_text(cell, f"{f1:.4f}" if f1 is not None else "—", size=9,
                       color=NAVY if chosen else GREY, bold=chosen)
            grid_ids.append(cell.shape_id)

    ch = picture(s, ASSETS / "charts/chart_params_accuracy.png", 6.28, 1.92, 6.05,
                 alt="Line chart: validation accuracy across three capacities for three learning rates")
    sel = text(s, 6.28, 5.66, 6.05, 1.00,
               "Selected on validation F1 = 0.6742 — not accuracy, and never on test data.\n"
               "The decision threshold was then tuned on validation probabilities only (0.33).",
               size=11, color=GREY, line_spacing=1.45)

    footer(s, 5)
    add_transition(s, "fade")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (False, col_groups[0], "fade", 360),
        (True, col_groups[1], "fade", 360),
        (True, col_groups[2], "fade", 360),
        (True, col_groups[3], "fade", 320),
        (False, chips_ids, "fade", 360),
        (True, [run_note.shape_id], "fade", 300),
        (False, grid_ids, "fade", 340),
        (False, [ch.shape_id], "wipeUp", 520),
        (True, [sel.shape_id], "fade", 360),
    ])
    notes(s, note_for(5))
    return s


# --------------------------------------------------------------------------- #
# Slide 6 — ANN results
# --------------------------------------------------------------------------- #
def slide_ann_results(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 6, "Module A · Results", "97.6 % accuracy hides\n28 missed failures", title_w=7.6)

    metrics = [
        ("Accuracy", pct(ANN_TEST["accuracy"]), CYAN),
        ("Precision", pct(ANN_TEST["precision"]), CYAN),
        ("Recall", pct(ANN_TEST["recall"]), ORANGE),
        ("F1-score", pct(ANN_TEST["f1"]), ORANGE),
        ("ROC-AUC", pct(ANN_TEST["roc_auc"]), CYAN),
    ]
    tiles = []
    for i, (lab, val, col) in enumerate(metrics):
        x = ML + i * 2.36
        ids = []
        ids.append(rect(s, x, 1.90, 2.18, 1.05, fill=STEEL).shape_id)
        ids.append(text(s, x + 0.20, 2.02, 1.8, 0.26, lab.upper(), size=9, color=DIM,
                        letter=1.6).shape_id)
        ids.append(text(s, x + 0.20, 2.32, 1.9, 0.48, val, size=21, color=col, bold=True,
                        font=FONT_SEMI).shape_id)
        tiles.append(ids)

    cm = picture(s, ASSETS / "charts/chart_confusion.png", 0.99, 3.28, 3.55,
                 alt="Confusion matrix: 1441 true negatives, 8 false alarms, 28 missed failures, 23 detected")
    cap = text(s, ML + 0.14, 6.30, 3.6, 0.26, "test set · 1,500 rows · 51 failures", size=9.5,
               color=DIM)

    big = text(s, 4.88, 3.00, 4.4, 0.90, f"{ANN_CM['fn']} of 51", size=46, color=ORANGE, bold=True,
               font=FONT_SEMI)
    sub = text(s, 4.88, 3.92, 4.42, 0.80,
               "actual failures were never detected. Recall is 45.10 % —\nthe model misses more than it catches.",
               size=12.5, color=GREY, line_spacing=1.4)
    cost = text(s, 4.88, 4.80, 4.45, 0.50,
                "A missed failure stops a line. A false alarm costs an inspection.",
                size=11.5, color=ORANGE, line_spacing=1.3)
    expl = text(s, 4.88, 5.42, 4.45, 0.70,
                f"Accuracy stays high because 96.6 % of test rows are healthy:\n"
                f"{ANN_CM['tn']:,} true negatives dominate the score.",
                size=10.5, color=DIM, line_spacing=1.4)
    foot = text(s, 4.88, 6.22, 4.5, 0.42,
                f"MEDIUM · {SELECTED['n_parameters']:,} parameters · threshold {THRESH} · "
                f"ROC-AUC {pct(ANN_TEST['roc_auc'])}",
                size=9, color=DIM, line_spacing=1.3)

    demo = rect(s, 9.62, 3.04, 2.86, 2.62, fill=STEEL)
    raw = DEMO["raw_feature_values"]
    demo_ids = [demo.shape_id]
    demo_ids.append(text(s, 9.84, 3.16, 2.44, 0.24, "VALIDATION EXAMPLE", size=9, color=CYAN,
                         bold=True, letter=1.6).shape_id)
    demo_ids.append(text(s, 9.84, 3.44, 2.44, 0.26, f"row {DEMO['UDI']:,}", size=13, color=WHITE,
                         bold=True).shape_id)
    demo_ids.append(text(s, 9.84, 3.74, 2.44, 0.96,
                         f"torque {raw['Torque [Nm]']:.1f} Nm\n"
                         f"tool wear {raw['Tool wear [min]']:.0f} min\n"
                         f"process {raw['Process temperature [K]']:.1f} K",
                         size=9.5, color=GREY, line_spacing=1.55).shape_id)
    demo_ids.append(text(s, 9.84, 4.58, 2.44, 0.24, "P(FAILURE)", size=9, color=DIM, letter=1.0).shape_id)
    demo_ids.append(text(s, 9.84, 4.82, 2.44, 0.40, f"{DEMO['probability_failure']:.3f}", size=20,
                         color=CYAN, bold=True, font=FONT_SEMI).shape_id)
    demo_ids.append(text(s, 9.84, 5.24, 2.44, 0.24, "correct at threshold 0.33", size=9, color=CYAN).shape_id)
    demo_ids.append(text(s, 9.84, 5.48, 2.44, 0.24, "a true positive, not a test row", size=9,
                         color=DIM).shape_id)

    footer(s, 6)
    add_transition(s, "fade")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (False, tiles[0] + tiles[1], "fade", 360),
        (False, tiles[2] + tiles[3] + tiles[4], "fade", 360),
        (False, [cm.shape_id], "wipeUp", 520),
        (True, [cap.shape_id], "fade", 300),
        (False, [big.shape_id], "fade", 560),
        (True, [sub.shape_id, cost.shape_id], "fade", 400),
        (True, [expl.shape_id, foot.shape_id], "fade", 320),
        (False, demo_ids, "fade", 400),
    ])
    notes(s, note_for(6))
    return s


# --------------------------------------------------------------------------- #
# Slide 7 — RNN data
# --------------------------------------------------------------------------- #
def slide_rnn_data(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 7, "Module B · Data", "A synthetic sensor with\nknown ground truth", title_w=8.4)

    ch = picture(s, ASSETS / "charts/chart_temperature.png", ML, 1.84, CW,
                 alt="Temperature series over 6000 readings with chronological train, validation and test bands")
    cap = text(s, ML, 4.86, CW, 0.56,
               "22 °C base + 6 °C daily cycle + 1.5 °C weekly cycle + Gaussian noise (σ 0.6 °C), seed 42 — the "
               "prescribed generator, unchanged.\n"
               "Chronological 70 / 15 / 15 split, never shuffled  ·  normalisation fitted on the training split only "
               "(μ 22.05, σ 4.40 °C).",
               size=10.5, color=DIM, line_spacing=1.42)

    facts = [
        ("6,000", "readings"),
        ("10 min", "sampling interval"),
        ("48", "window = 8 hours"),
        ("1 step", "forecast horizon"),
    ]
    ids = []
    for i, (big, small) in enumerate(facts):
        x = ML + i * 2.36
        ids.append(rect(s, x, 5.58, 2.18, 0.98, fill=STEEL).shape_id)
        ids.append(text(s, x + 0.22, 5.72, 1.8, 0.38, big, size=18, color=WHITE, bold=True,
                        font=FONT_SEMI).shape_id)
        ids.append(text(s, x + 0.22, 6.14, 1.9, 0.28, small, size=10, color=GREY).shape_id)

    warn = rect(s, ML + 4 * 2.36, 5.58, 2.18, 0.98, fill=None, line=ORANGE, lw=1.0)
    shape_text(warn, "Synthetic data —\nnot factory measurements", size=10, color=ORANGE, bold=True)

    footer(s, 7)
    add_transition(s, "wipe")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (False, [ch.shape_id], "wipeUp", 560),
        (True, [cap.shape_id], "fade", 340),
        (False, ids, "fade", 380),
        (True, [warn.shape_id], "appear", 1),
    ])
    notes(s, note_for(7))
    return s


# --------------------------------------------------------------------------- #
# Slide 8 — RNN models, sliding window, LSTM gates
# --------------------------------------------------------------------------- #
def slide_rnn_arch(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 8, "Module B · Models", "From persistence to gating:\nfour forecasters", title_w=8.4)

    cards = [
        ("NAIVE", "Persistence", "y(t+1) = y(t)", "Assumes the next reading equals\nthe last one. A hard baseline\nto beat.",
         "0", DIM),
        ("MLP", "Flattened window", "48 → 64 → 1", "Sees the window as one fixed\nvector. No notion of order\nwhatsoever.",
         "3,201", GREY),
        ("SIMPLERNN", "One hidden state", "48 → 32 → 1", "Carries a single state across\nthe 48 steps — the first real\nmemory.",
         "1,121", CYAN),
        ("LSTM", "Gated memory", "48 → 32 → 1", "Input, forget and output gates\ndecide what the cell keeps,\nwrites and exposes.",
         "4,385", CYAN),
    ]
    all_ids = []
    for i, (name, tag, arch, desc, params, col) in enumerate(cards):
        x = ML + i * 2.96
        ids = []
        ids.append(rect(s, x, 1.90, 2.76, 3.10, fill=STEEL).shape_id)
        ids.append(rect(s, x, 1.90, 2.76, 0.045, fill=col).shape_id)
        ids.append(text(s, x + 0.26, 2.08, 2.3, 0.26, name, size=10.5, color=col, bold=True,
                        letter=1.0).shape_id)
        ids.append(text(s, x + 0.26, 2.34, 2.3, 0.26, tag, size=11, color=WHITE, bold=True,
                        font=FONT_SEMI).shape_id)
        box = rect(s, x + 0.26, 2.70, 2.24, 0.48, fill=NAVY, line=RULE, lw=0.75)
        shape_text(box, arch, size=10, color=GREY)
        ids.append(box.shape_id)
        ids.append(text(s, x + 0.26, 3.30, 2.26, 0.84, desc, size=10, color=GREY,
                        line_spacing=1.38).shape_id)
        ids.append(text(s, x + 0.26, 4.34, 2.24, 0.22, "PARAMETERS", size=9, color=DIM,
                        letter=1.4).shape_id)
        ids.append(text(s, x + 0.26, 4.54, 2.24, 0.32, params, size=16, color=col, bold=True,
                        font=FONT_SEMI).shape_id)
        all_ids.append(ids)

    # --- sliding window schematic (progressive reveal: three steps) ---------- #
    win_title = [text(s, ML, 5.16, 4.2, 0.24, "SLIDING WINDOW — STEP FORWARD ONE READING", size=9,
                      color=CYAN, bold=True, letter=1.4).shape_id]
    win_rows = []
    for r in range(3):
        y = 5.46 + r * 0.40
        row = [text(s, ML, y + 0.02, 0.34, 0.22, ("t", "t+1", "t+2")[r], size=9,
                    color=DIM).shape_id]
        for i in range(11):
            fill = CYAN if r <= i < r + 4 else (ORANGE if i == r + 4 else RULE)
            row.append(rect(s, 1.22 + i * 0.268, y, 0.22, 0.18, fill=fill).shape_id)
        row.append(text(s, 4.30, y + 0.01, 1.40, 0.22, "→ next value", size=9,
                        color=ORANGE).shape_id)
        win_rows.append(row)
    win_caption = [text(s, ML, 6.66, 5.0, 0.24,
                        "48 readings = 8 hours of history for one 10-minute-ahead forecast",
                        size=9, color=DIM).shape_id]

    # --- LSTM cell schematic ------------------------------------------------ #
    gate_ids = []
    gate_ids.append(text(s, 5.62, 5.16, 6.8, 0.24, "LSTM CELL — THREE GATES ON A CELL STATE", size=9,
                         color=CYAN, bold=True, letter=1.4).shape_id)
    cells = [("C(t−1)", "state"), ("forget", "σ gate"), ("+ input", "tanh"), ("output", "σ gate"),
             ("C(t)", "state")]
    for i, (lab, sub_lab) in enumerate(cells):
        x = 5.62 + i * 1.38
        box = rect(s, x, 5.50, 1.14, 0.48, fill=STEEL, line=CYAN, lw=0.9,
                   shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.18)
        shape_text(box, lab, size=9.5, color=WHITE, bold=True)
        gate_ids.append(box.shape_id)
        gate_ids.append(text(s, x, 6.02, 1.14, 0.22, sub_lab, size=9, color=DIM,
                             align=PP_ALIGN.CENTER).shape_id)
        if i < 4:
            gate_ids.append(text(s, x + 1.14, 5.50, 0.24, 0.48, "→", size=11, color=DIM,
                                 anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER).shape_id)
    gate_ids.append(text(s, 5.62, 6.40, 6.6, 0.24, "Gating is what lets the cell remember the phase of a daily cycle.",
                         size=9, color=DIM).shape_id)

    footer(s, 8)
    add_transition(s, "fade")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (False, all_ids[0], "fade", 360),
        (True, all_ids[1], "fade", 360),
        (True, all_ids[2], "fade", 360),
        (True, all_ids[3], "fade", 360),
        (False, win_title + win_rows[0], "wipeLeft", 340),
        (True, win_rows[1], "wipeLeft", 340),
        (True, win_rows[2], "wipeLeft", 340),
        (True, win_caption, "fade", 300),
        (False, gate_ids, "fade", 380),
    ])
    notes(s, note_for(8))
    return s


# --------------------------------------------------------------------------- #
# Slide 9 — RNN results
# --------------------------------------------------------------------------- #
def slide_rnn_results(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 9, "Module B · Results", "An 8-hour window and LSTM gating\ngive the best forecast",
                  title_w=9.6, size=28)

    left = text(s, ML, 1.86, 3.4, 0.28, "WINDOW 48 · TEST MAE °C", size=9, color=CYAN, bold=True,
                letter=1.8)
    gain = chip(s, 4.40, 1.80, 1.55, 0.32, f"−{LSTM_GAIN:.0f} % vs naive", color=ORANGE, size=9.5)
    ch1 = picture(s, ASSETS / "charts/chart_model_mae.png", 0.77, 2.16, 5.35,
                  alt="Bar chart: test MAE for naive, MLP, SimpleRNN and LSTM at window 48")
    right = text(s, 7.36, 1.86, 4.6, 0.28, "WINDOW SIZE SENSITIVITY", size=9, color=CYAN, bold=True,
                 letter=1.8)
    ch2 = picture(s, ASSETS / "charts/chart_windows.png", 7.34, 2.16, 4.55,
                  alt="Grouped bar chart: MLP and LSTM test MAE for windows 6, 48 and 144")

    cap1 = text(s, 0.83, 5.22, 5.30, 0.30,
                f"naive {MAE['Naive']:.4f} · MLP {MAE['MLP']:.4f} · SimpleRNN {MAE['SimpleRNN']:.4f} · "
                f"LSTM {MAE['LSTM']:.4f} °C",
                size=9.5, color=DIM)
    cap2 = text(s, 7.36, 5.22, 4.6, 0.30, "windows 6 / 48 / 144  ·  894 / 852 / 756 targets", size=9.5,
                color=DIM)
    box = rect(s, ML, 5.66, CW, 0.98, fill=STEEL)
    box_ids = [box.shape_id]
    box_ids.append(text(s, ML + 0.24, 5.76, 2.05, 0.24, "FAIRNESS CHECK", size=9.5, color=ORANGE,
                        bold=True, letter=1.6).shape_id)
    box_ids.append(text(s, ML + 0.24, 6.02, 11.1, 0.56,
                        "Each window is scored on a different number of targets, so I rescored all three on the same "
                        "756 timestamps: LSTM 0.6497 · 0.5265 · 0.5338 °C against a naive 0.7281 °C.\n"
                        "The ranking does not change — “window 48 is best” is not an artefact of which samples each "
                        "window happened to reach.",
                        size=10, color=GREY, line_spacing=1.45).shape_id)

    footer(s, 9)
    add_transition(s, "fade")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (False, [left.shape_id, ch1.shape_id], "wipeUp", 540),
        (True, [cap1.shape_id, gain.shape_id], "fade", 320),
        (False, [right.shape_id, ch2.shape_id], "wipeUp", 540),
        (True, [cap2.shape_id], "fade", 320),
        (False, box_ids, "fade", 420),
    ])
    notes(s, note_for(9))
    return s


# --------------------------------------------------------------------------- #
# Slide 10 — ANN vs RNN
# --------------------------------------------------------------------------- #
def slide_compare(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 10, "Synthesis", "The structure of the problem\npicks the model", title_w=8.6)

    lab_x, ann_x, rnn_x = ML, 3.05, 7.82
    lab_w, ann_w, rnn_w = 2.05, 4.55, 4.48
    top = 2.02
    hrow, rh = 0.54, 0.56

    hdr = rect(s, ann_x, top, ann_w, hrow, fill=STEEL)
    shape_text(hdr, "ANN  ·  PREDICTIVE MAINTENANCE", size=10, color=CYAN, bold=True)
    hdr2 = rect(s, rnn_x, top, rnn_w, hrow, fill=STEEL)
    shape_text(hdr2, "RNN  ·  TEMPERATURE FORECASTING", size=10, color=ORANGE, bold=True)

    rows = [
        ("Task", "Classification", "Regression"),
        ("Input", "8 tabular features", "48-step sequence"),
        ("Output", "P(failure) at a threshold", "Next temperature value"),
        ("Data", "AI4I 2020 — real, imbalanced", "Synthetic — stationary"),
        ("Metric", "F1, recall, ROC-AUC", "MAE in °C"),
        ("Key result", "F1 0.5610 · recall 45.10 %", "MAE 0.5226 °C · LSTM"),
    ]
    ids = []
    for i, (lab, a, r) in enumerate(rows):
        y = top + hrow + i * rh
        if i % 2 == 0:
            bg = rect(s, lab_x, y, (rnn_x + rnn_w) - lab_x, rh, fill=STEEL, alpha=40)
            ids.append(bg.shape_id)
        ids.append(text(s, lab_x, y + 0.17, lab_w, 0.28, lab, size=10.5, color=DIM).shape_id)
        ids.append(text(s, ann_x + 0.02, y + 0.14, ann_w - 0.1, 0.32, a, size=12.5, color=WHITE).shape_id)
        ids.append(text(s, rnn_x + 0.02, y + 0.14, rnn_w - 0.1, 0.32, r, size=12.5, color=WHITE).shape_id)

    con = text(s, ML, 5.98, CW, 0.56,
               "Tabular rows without order call for a feed-forward network.  Ordered readings call for recurrence.",
               size=15, color=CYAN, line_spacing=1.25)
    con2 = text(s, ML, 6.52, CW, 0.30,
                "Same discipline in both cases: no leakage, validation-only decisions, one final test evaluation.",
                size=10.5, color=DIM)

    footer(s, 10)
    add_transition(s, "fade")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (True, [hdr.shape_id, hdr2.shape_id], "fade", 340),
        (False, ids[:12], "fade", 380),
        (True, ids[12:], "fade", 380),
        (False, [con.shape_id], "fade", 460),
        (True, [con2.shape_id], "fade", 320),
    ])
    notes(s, note_for(10))
    return s


# --------------------------------------------------------------------------- #
# Slide 11 — limitations and future work
# --------------------------------------------------------------------------- #
def slide_limits(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 11, "Scope", "What this work does —\nand does not — prove", title_w=8.4)

    lim = [
        (f"Recall is 45.10 % — {ANN_CM['fn']} of 51 failures missed.", "A conservative model is still a risky one."),
        ("One seed (42), no confidence intervals.", "Differences of a few points are not resolved."),
        ("Temperature data is synthetic and stationary.", "No seasonality shifts, no sensor drift."),
        ("No probability calibration, no failure-mode analysis.", "Probabilities are ranked, not trusted."),
        ("No cost model and no deployment trial.", "The plant economics are unmeasured."),
    ]
    fut = [
        ("Real production sensor histories.", "Replace the benchmark with plant data."),
        ("Multi-seed runs with intervals.", "Report mean and spread, not one run."),
        ("Cost-sensitive thresholds.", "Tune the operating point on downtime cost."),
        ("Calibrated probabilities.", "Make 0.33 mean what it says."),
        ("Failure-mode-specific models.", "Separate tool wear from heat dissipation."),
    ]

    heads, columns = [], []
    for x, accent, title_txt, items in [
        (ML, ORANGE, "LIMITATIONS", lim),
        (6.92, CYAN, "NEXT STEPS", fut),
    ]:
        heads += [text(s, x, 1.92, 4.0, 0.26, title_txt, size=9.5, color=accent, bold=True,
                       letter=2.0).shape_id,
                  rect(s, x, 2.22, 5.56, 0.02, fill=accent).shape_id]
        col = []
        for i, (main, sub) in enumerate(items):
            y = 2.44 + i * 0.88
            col.append([rect(s, x, y + 0.10, 0.10, 0.10, fill=accent, shape=MSO_SHAPE.OVAL).shape_id,
                        text(s, x + 0.26, y, 5.3, 0.30, main, size=12, color=WHITE).shape_id,
                        text(s, x + 0.26, y + 0.30, 5.3, 0.28, sub, size=10.5, color=DIM).shape_id])
        columns.append(col)

    footer(s, 11)
    add_transition(s, "fade")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (True, heads, "fade", 320),
        (False, columns[0][0] + columns[0][1], "fade", 360),
        (True, columns[0][2] + columns[0][3] + columns[0][4], "fade", 360),
        (False, columns[1][0] + columns[1][1], "fade", 360),
        (True, columns[1][2] + columns[1][3] + columns[1][4], "fade", 360),
    ])
    notes(s, note_for(11))
    return s


# --------------------------------------------------------------------------- #
# Slide 12 — conclusion
# --------------------------------------------------------------------------- #
def slide_conclusion(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, fill=NAVY)
    head = header(s, 12, "Conclusion", "What the two experiments taught me", title_w=9.6)

    items = [
        ("01", "Evaluation design matters more than architecture.",
         f"Lowering the threshold from 0.5 to 0.33 moved test recall from 39.2 % to 45.1 % on the same model. "
         f"Seventy times more capacity moved accuracy by about one point."),
        ("02", "The model should follow the data.",
         "Rows without order call for a feed-forward network. Ordered readings call for recurrence. Neither is "
         "“better” in the abstract."),
        ("03", "Honest reporting is part of the result.",
         f"{pct(ANN_TEST['accuracy'])} accuracy and 45.1 % recall describe the same classifier. Only one of them "
         f"tells a maintenance team what to expect."),
    ]
    ids = []
    for i, (num, title_txt, body) in enumerate(items):
        x = ML + i * 3.96
        ids.append(rect(s, x, 2.06, 3.76, 3.16, fill=STEEL).shape_id)
        ids.append(text(s, x + 0.30, 2.24, 1.0, 0.3, num, size=11, color=CYAN, bold=True,
                        letter=1.6).shape_id)
        ids.append(text(s, x + 0.30, 2.56, 3.16, 1.00, title_txt, size=14, color=WHITE, bold=True,
                        line_spacing=1.26).shape_id)
        ids.append(text(s, x + 0.30, 3.42, 3.16, 1.55, body, size=11.5, color=GREY,
                        line_spacing=1.44).shape_id)

    close = text(s, ML, 5.74, CW, 0.56,
                 "A model is only useful if we can state precisely what it fails to do.",
                 size=19, color=CYAN, font=FONT_SEMI)

    footer(s, 12)
    add_transition(s, "fade")
    add_timing(s, [
        (True, head, "wipeLeft", 400),
        (False, ids[:3], "fade", 400),
        (True, ids[3:6], "fade", 400),
        (True, ids[6:], "fade", 400),
        (False, [close.shape_id], "fade", 520),
    ])
    notes(s, note_for(12))
    return s


# --------------------------------------------------------------------------- #
# Slide 13 — thank you
# --------------------------------------------------------------------------- #
def slide_thanks(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    cover_picture(s, ASSETS / "photography/closing_factory_wireframe.jpg",
                  alt="Cyan wireframe industrial plant silhouette, decorative closing background")
    gradient_veil(s, 0, 0, W, H, [(0, NAVY, 26), (0.42, NAVY, 62), (0.60, NAVY, 92),
                                  (0.76, NAVY, 100), (100, NAVY, 100)], angle=90)

    rule = rect(s, ML, 4.72, 0.85, 0.05, fill=CYAN)
    thanks = text(s, ML, 4.98, 10.0, 0.85, "Thank you for your attention.", size=40, color=WHITE,
                  bold=True, font=FONT_SEMI)
    q = text(s, ML, 5.98, 6.0, 0.45, "Questions?", size=22, color=CYAN)
    who = text(s, ML, 6.62, 7.0, 0.3, "Anouer Chouikh  ·  Smart Factory AI", size=11, color=DIM)

    add_transition(s, "fade")
    add_timing(s, [
        (True, [rule.shape_id, thanks.shape_id], "fade", 520),
        (True, [q.shape_id], "fade", 400),
        (True, [who.shape_id], "fade", 320),
    ])
    notes(s, note_for(13))
    return s


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)

    for fn in (slide_title, slide_problem, slide_overview, slide_ann_data, slide_ann_arch,
               slide_ann_results, slide_rnn_data, slide_rnn_arch, slide_rnn_results, slide_compare,
               slide_limits, slide_conclusion, slide_thanks):
        fn(prs)

    prs.core_properties.title = "Smart Factory AI — Intelligent Predictive Maintenance & Temperature Forecasting"
    prs.core_properties.author = "Anouer Chouikh"
    prs.core_properties.subject = "ANN predictive maintenance on AI4I 2020 · RNN temperature forecasting"
    prs.core_properties.keywords = "predictive maintenance, ANN, RNN, LSTM, AI4I 2020, time series"
    prs.core_properties.comments = "Analytical project; not deployed. Narrated deck."
    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"wrote {path}  ({len(Presentation(path).slides._sldIdLst)} slides)")
