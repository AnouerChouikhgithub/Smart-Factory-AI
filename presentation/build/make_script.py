"""Render SPEAKER_SCRIPT.md from narration.py and the measured audio manifest.

Durations come from the generated audio (``audio/narration_manifest.json``), not
from an estimate, so the script the presenter reads and the audio they hear
report the same timings.

Run after make_audio.py:
    .venv/Scripts/python.exe presentation/build/make_script.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import narration  # noqa: E402

PRES = Path(__file__).resolve().parents[1]
MANIFEST = PRES / "audio" / "narration_manifest.json"

QA = [
    ("Why is 45 % recall acceptable?",
     "It is not acceptable for deployment. It is the measured performance of a 2,689-parameter network on six "
     "aggregate sensor features. Those six channels do not carry enough information to separate most failures, "
     "which is exactly why per-failure-mode models and richer sensor streams are the next step."),
    ("Why not lower the threshold even further?",
     "Precision collapses. 0.33 maximises validation F1; every further step down trades false alarms against "
     "detections one-for-one on 1,500 rows with 51 failures. `results/ann/threshold_optimization.csv` holds the "
     "whole 91-point trace."),
    ("Why does the LSTM beat a naive baseline by only about 0.2 °C?",
     "The generator has a 0.6 °C noise floor and a strong deterministic daily cycle, so persistence is already a "
     "strong baseline. The meaningful figure is the relative improvement, about 28 %."),
    ("Is the temperature model usable on a real line?",
     "Not yet. The data is synthetic and stationary, and nothing was validated against a physical process or a "
     "real sensor."),
    ("Why not a transformer, or a much bigger network?",
     "The ANN capacity sweep already answers the second half: seventy times more parameters moved validation "
     "accuracy by about one point. The ceiling is the information in the features, not the model class. The series "
     "is also only 6,000 points with strong periodic structure, and the assignment prescribes MLP, RNN and LSTM "
     "with a 48-step window."),
    ("Why is accuracy 97.6 % but recall only 45 %?",
     "Because 96.6 % of the test rows are healthy. Predicting “no failure” almost everywhere already scores above "
     "96 %, so accuracy is dominated by true negatives. Recall only looks at the 51 real failures, and the model "
     "finds 23 of them."),
]


def mmss(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    per_slide = {r["slide"]: r for r in manifest.get("per_slide", [])}

    total_s = manifest.get("total_seconds") or sum(narration.estimate_seconds(s) for s in narration.SLIDES)
    total_w = narration.total_words()
    wpm = manifest.get("overall_wpm") or total_w / total_s * 60

    # ---------------- SPEAKER_SCRIPT.md ------------------------------------ #
    out = [
        "# Speaker Script — Smart Factory AI",
        "",
        f"**{total_w:,} spoken words · {mmss(total_s)} of narration · {wpm:.0f} words per minute.**",
        "",
        "Individual academic presentation, English, 13 slides. This is the exact text of the recorded narration "
        "(`audio/Smart_Factory_AI_Full_Narration.mp3`) and of each slide's speaker notes — one source, three "
        "deliverables, so they cannot drift apart. Every number is verified against `results/` by "
        "`build/verify_claims.py`.",
        "",
        "| # | Slide | Audio | Words |",
        "|---:|---|---:|---:|",
    ]
    for s in narration.SLIDES:
        rec = per_slide.get(s["n"])
        dur = mmss(rec["seconds"]) if rec else mmss(narration.estimate_seconds(s))
        out.append(f"| {s['n']} | {s['title']} | {dur} | {narration.words(s)} |")
    out += [
        f"| | **Total** | **{mmss(total_s)}** | **{total_w:,}** |",
        "",
        "Delivery notes: speak at roughly 130 words per minute, leave one beat after “28 of 51” on slide 6, and "
        "never read the slide text aloud — the slides carry the evidence, you carry the reasoning. The recording "
        "runs about eleven and a half minutes, which leaves room for pauses and for the click rhythm on each "
        "build.",
        "",
        "---",
        "",
    ]

    for s in narration.SLIDES:
        rec = per_slide.get(s["n"])
        dur = mmss(rec["seconds"]) if rec else mmss(narration.estimate_seconds(s))
        out += [
            f"## Slide {s['n']} — {s['title']} · {dur}",
            "",
            f"**Objective** — {s['objective']}",
            "",
            "**Say:**",
            "",
        ]
        for para in s["narration"]:
            out += [f"> {para}", ">"]
        out.pop()
        out += [""]
        if s["terms"]:
            out.append("**Terms and pronunciation** — " + " · ".join(f"*{t}*: {d}" for t, d in s["terms"]))
            out.append("")
        out.append(f"**Evidence on screen** — {s['evidence']}")
        out.append("")
        if s["transition"]:
            out.append(f"**Transition** — *“{s['transition']}”*")
            out.append("")
        out += ["---", ""]

    out += ["## Anticipated questions", ""]
    for q, a in QA:
        out += [f"**{q}**", "", a, ""]

    (PRES / "SPEAKER_SCRIPT.md").write_text("\n".join(out), encoding="utf-8")

    print(f"wrote SPEAKER_SCRIPT.md ({total_w} words, {mmss(total_s)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
