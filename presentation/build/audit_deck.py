"""Structural audit of the built deck: geometry, notes sync, timing, typography.

Prints a Markdown report and exits non-zero if a hard check fails.

Checks
* 13 slides at 13.333 x 7.5 in
* every slide has a transition and an animation timeline
* speaker notes equal the narration module exactly (no drift)
* no shape placed outside the slide frame
* minimum font size per slide, and the overall size distribution
* key numbers actually present in the slide text
* PDF page count matches the deck

Run:  .venv/Scripts/python.exe presentation/build/audit_deck.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

sys.path.insert(0, str(Path(__file__).resolve().parent))
import narration  # noqa: E402

PRES = Path(__file__).resolve().parents[1]
PPTX = PRES / "Smart_Factory_AI_Presentation.pptx"
PDF = PRES / "Smart_Factory_AI_Presentation.pdf"

failures: list[str] = []
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"


def slide_text(slide) -> str:
    parts = []
    for sh in slide.shapes:
        if sh.has_text_frame:
            parts.append(sh.text_frame.text)
    return "\n".join(parts)


def main() -> int:
    prs = Presentation(PPTX)
    W, H = prs.slide_width, prs.slide_height
    n = len(prs.slides)

    print(f"# Deck audit\n")
    print(f"- File: `{PPTX.name}` ({PPTX.stat().st_size:,} bytes)")
    print(f"- Slides: {n}")
    print(f"- Size: {W / 914400:.3f} x {H / 914400:.3f} in ({W / 914400 * 25.4:.1f} x "
          f"{H / 914400 * 25.4:.1f} mm), 16:9")
    if n != 13:
        failures.append(f"expected 13 slides, found {n}")
    if abs(W / H - 16 / 9) > 0.001:
        failures.append("slide aspect ratio is not 16:9")

    print("\n| # | Shapes | Effects | Click groups | Auto steps | Transition | Notes words | Min font | "
          "Out of frame |")
    print("|---:|---:|---:|---:|---:|---|---:|---:|---|")
    sizes = Counter()
    for i, slide in enumerate(prs.slides, 1):
        effects = len(slide._element.findall(".//{http://schemas.openxmlformats.org/presentationml/2006/main}cTn"))
        trans = slide._element.find(
            "{http://schemas.openxmlformats.org/presentationml/2006/main}transition")
        has_timing = slide._element.find(
            "{http://schemas.openxmlformats.org/presentationml/2006/main}timing") is not None
        if trans is None:
            failures.append(f"slide {i}: no transition")
        if not has_timing:
            failures.append(f"slide {i}: no animation timeline")

        notes_txt = slide.notes_slide.notes_text_frame.text
        expected = narration.notes_text(next(s for s in narration.SLIDES if s["n"] == i))
        if notes_txt.strip() != expected.strip():
            failures.append(f"slide {i}: speaker notes differ from narration.py")

        outside = []
        min_size = 99.0
        for sh in slide.shapes:
            try:
                if sh.left is None:
                    continue
                l, t, w, h = sh.left, sh.top, sh.width, sh.height
            except Exception:
                continue
            if l < -Emu(9144) or t < -Emu(9144) or l + w > W + Emu(9144) or t + h > H + Emu(9144):
                outside.append(sh.name)
            if sh.has_text_frame:
                for para in sh.text_frame.paragraphs:
                    for run in para.runs:
                        if run.font.size:
                            pt = run.font.size.pt
                            sizes[pt] += 1
                            min_size = min(min_size, pt)
        if outside:
            failures.append(f"slide {i}: {len(outside)} shape(s) outside the frame")

        main_seq = slide._element.find(f".//{P}cTn[@nodeType='mainSeq']")
        pars = main_seq.findall(f"{P}childTnLst/{P}par") if main_seq is not None else []
        clicks = 0
        for par in pars:
            cond = par.find(f"{P}cTn/{P}stCondLst/{P}cond")
            if cond is not None and cond.get("delay") == "indefinite":
                clicks += 1
        entr = len(slide._element.findall(f".//{P}cTn[@presetClass='entr']"))
        tkind = "none"
        if trans is not None:
            kids = list(trans)
            tkind = kids[0].tag.split("}")[1] if kids else "?"
        print(f"| {i} | {len(slide.shapes)} | {entr} | {clicks} | "
              f"{len(pars) - clicks} | {tkind} | {len(notes_txt.split())} | "
              f"{min_size:.1f} pt | {'none' if not outside else ', '.join(outside[:3])} |")

    print("\n## Font size distribution (all runs)")
    print("\n| Size | Runs |")
    print("|---:|---:|")
    for pt, c in sorted(sizes.items()):
        print(f"| {pt:.1f} pt | {c} |")
    small = sum(c for pt, c in sizes.items() if pt < 9)
    print(f"\n- Runs below 9 pt: {small}")
    print(f"- Runs at 14 pt or larger (headline/number level): {sum(c for pt, c in sizes.items() if pt >= 14)}")
    print(f"- Distinct sizes: {len(sizes)}")

    print("\n## Key claims present in slide text")
    claims = {
        4: ["10,000", "339", "3.39", "51", "TWF", "one-hot"],
        5: ["161", "2,689", "11,521", "0.6742", "0.33"],
        6: ["97.60", "74.19", "45.10", "56.10", "96.65", "1,441", "28 of 51"],
        7: ["6,000", "10 min", "48", "0.6"],
        8: ["3,201", "1,121", "4,385"],
        9: ["0.7264", "0.5689", "0.5551", "0.5226", "756", "0.7281"],
        11: ["45.10", "28 of 51"],
        12: ["97.60", "45.1"],
    }
    for idx, needles in claims.items():
        text = slide_text(prs.slides[idx - 1])
        missing = [x for x in needles if x not in text]
        status = "all present" if not missing else f"MISSING {missing}"
        if missing:
            failures.append(f"slide {idx}: missing {missing}")
        print(f"- slide {idx}: {status}")

    # ---- PDF correspondence ----------------------------------------------- #
    if PDF.exists():
        data = PDF.read_bytes()
        counts = [int(m.group(1)) for m in re.finditer(rb"/Count\s+(\d+)", data)]
        pages = max(counts) if counts else 0
        print(f"\n## PDF\n\n- `{PDF.name}`: {PDF.stat().st_size:,} bytes, {pages} pages")
        if pages != n:
            failures.append(f"PDF has {pages} pages, deck has {n}")
    else:
        failures.append("PDF missing")

    print("\n## Result")
    if failures:
        for f in failures:
            print(f"- FAIL: {f}")
        return 1
    print("- ALL_STRUCTURAL_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
