# Presentation Blueprint — Smart Factory AI

**Format:** 16:9 (13.333 × 7.5 in), 13 slides, English, individual academic project.
**Narration:** 11:18.7 recorded (1,511 words, 133.6 wpm). 33 click groups; 379 entrance effects.
**Narrative spine:** *From factory data to intelligent predictions* — problem → data → preparation → models → evaluation → interpretation → limits → conclusion.
**One rule the deck never breaks:** the ANN and the RNN are two independent experiments sharing a methodology. No slide, note or sentence claims they form a deployed system.

---

## 1. Architecture at a glance

| # | Title (what it claims, not what it covers) | Objective | Evidence on screen | Transition | Audio |
|---:|---|---|---|---|---:|
| 1 | Smart Factory AI | Open with the question, name the two experiments, promise honesty about limits | Full-bleed factory hall, kicker, subtitle, author block, dataset tag | fade | 0:27 |
| 2 | Unplanned downtime starts as a signal nobody watched | Why failure prediction and temperature forecasting are worth doing | Worn-gear photograph, two numbered challenges, cost-asymmetry band, hinge question | fade | 0:46 |
| 3 | Two independent experiments, one shared discipline | Separate the modules before any result appears | 4-step flow (Data → Preprocessing → Model → Evaluation), Module A / Module B cards, “not one integrated system” band | fade | 0:53 |
| 4 | A clean benchmark with a 3.39 % failure rate | Dataset, leakage risk, split and the imbalance decision | 4 statistic tiles, class-imbalance chart, 5-step preparation pipeline, imbalance study band | wipe | 1:13 |
| 5 | Three capacities, three learning rates, one selection rule | Capacity is not the bottleneck; selection stayed on validation | 8→6→5→1 network diagram, capacity chips, 3×3 validation-F1 matrix, accuracy-vs-capacity chart, selection rule | fade | 1:01 |
| 6 | 97.6 % accuracy hides 28 missed failures | Make accuracy vs failure detection concrete | 5 metric tiles, confusion matrix, “28 of 51”, cost-of-a-miss line, real validation row card | fade | 1:09 |
| 7 | A synthetic sensor with known ground truth | Say “synthetic” first, then split, scaling and horizon | 6,000-point series with train/val/test bands, two-line provenance caption, 4 fact tiles, synthetic-data warning | wipe | 0:56 |
| 8 | From persistence to gating: four forecasters | Explain the sliding window and why gating helps, before any error | 4 model cards with parameter counts, sliding-window schematic (3 progressive steps), LSTM cell schematic | fade | 1:02 |
| 9 | An 8-hour window and LSTM gating give the best forecast | Report MAE honestly, then show the window study survives a re-check | Test-MAE bars, window-size bars, “−28 % vs naive” chip, fairness-check box | fade | 1:11 |
| 10 | The structure of the problem picks the model | Synthesis: architecture follows data structure, discipline is constant | Six-row ANN/RNN comparison table, one conclusion line | fade | 0:52 |
| 11 | What this work does — and does not — prove | State every limitation before the audience finds it | Two columns: 5 limitations, 5 next steps | fade | 0:52 |
| 12 | What the two experiments taught me | Three defensible conclusions, one closing sentence | Three numbered cards, one closing line | fade | 0:36 |
| 13 | Thank you | Close cleanly and invite questions | Wireframe plant silhouette, thanks, “Questions?” | fade | 0:11 |

Transitions: 11 × fade (medium) and 2 × wipe-up, used only where a new module starts (slides 4 and 7). The variation marks a section boundary without becoming decoration.

---

## 2. Animation map

Every build is one *beat*: objects inside a group share a click and animate together (`withEffect`), so the audience never waits for a queue of shapes. Durations stay inside 300–560 ms. Slide 1 and slide 13 reveal themselves with no click at all.

| # | Clicks | Auto steps | What happens |
|---:|---:|---:|---|
| 1 | 0 | 4 | Kicker wipes left → title fades (520 ms) → subtitle fades → credits fade |
| 2 | 4 | 1 | Header auto → challenge 01 → challenge 02 → cost band wipes up → hinge question fades |
| 3 | 3 | 2 | Header + flow auto → Module A card → Module B card → warning band wipes up |
| 4 | 3 | 9 | Header + tiles auto → chart wipes up (caption follows) → pipeline header, then its five steps auto in order → imbalance band |
| 5 | 4 | 6 | Header auto → input layer → hidden layers → output + labels → capacity chips, run line, 3×3 F1 matrix → chart, then selection note |
| 6 | 5 | 4 | Header auto → accuracy + precision → recall + F1 + AUC → confusion matrix, caption → “28 of 51”, then explanation → cost line and footnote → validation card |
| 7 | 2 | 3 | Header auto → series chart wipes up, caption follows → fact tiles → synthetic-data warning (appear) |
| 8 | 3 | 7 | Header auto → four model cards in sequence → window schematic: row t, then t+1, then t+2 (wipe left) → LSTM cell |
| 9 | 3 | 3 | Header auto → MAE chart + labels → window chart → fairness box |
| 10 | 2 | 4 | Header + column headers auto → first three rows → last three rows → conclusion line |
| 11 | 2 | 4 | Header + column heads auto → limitations 1–3 → 4–5 → next steps 1–3 → 4–5 |
| 12 | 2 | 3 | Header auto → card 01, then 02 and 03 → closing sentence |
| 13 | 0 | 3 | Rule + thanks fade (520 ms) → “Questions?” → author line |

Effect vocabulary: **Fade** (default reveal), **Wipe up** (charts, bands — the motion follows the reading direction), **Wipe left** (kicker and the three window steps), **Appear** (the one warning box that must not feel like motion). No spins, bounces or zooms.

---

## 3. Design system

**Palette.** Deep navy `#101827` (ground), steel blue `#17263B` (cards), cyan `#00C2D1` (AI/data, positive emphasis, structure), industrial orange `#FF9F43` (industrial signal, warnings, the thing the audience must not miss), white `#FFFFFF` (headlines, primary values), light grey `#CBD5E1` (body), grey-blue `#7C8DA6` (secondary), rule `#2A3B52`.

Semantics are fixed: cyan never marks a warning; orange never marks a neutral fact. The one place both appear together is the confusion matrix, where orange marks the 28 missed failures.

**Typography.** Segoe UI / Segoe UI Semibold. Measured scale (25 distinct sizes, smallest 9.0 pt):

| Role | Size |
|---|---|
| Display / thesis | 40–60 pt |
| Big result numbers | 22–46 pt |
| Slide titles | 30 pt (28 pt on slide 5 to clear the network diagram) |
| Section / card headlines | 14–19 pt |
| Explanatory body | 11.5–13.5 pt |
| Secondary body | 10–11.5 pt |
| Supporting labels, chart annotations | 9–10 pt |

Every number in the deck is ≥ 9 pt; the audit reports 0 runs below 9 pt.

**Grid.** Margins 0.85 in left, 12.483 in right (11.633 in content width), header block 0.41–1.78 in, footer rule at 6.98 in. Titles sit at the same y on every slide; cards use a 0.05 in accent bar on the leading edge.

**Chrome.** Kicker (cyan rule + tracked caps), title, footer with deck name and `NN / 13`. Slide 1 and 13 deliberately carry no footer.

---

## 4. Evidence discipline

| Rule | How it is enforced |
|---|---|
| Charts cannot drift from the numbers | `build_charts.py` reads `results/ann/*`, `results/rnn/*` and `data/generated/temperature_series.csv` at render time |
| Slide text cannot drift from the artifacts | `verify_claims.py` checks 67 claims against the JSON/CSV sources and fails the build on any mismatch |
| Notes cannot drift from the audio | `narration.py` is the single source for notes, `SPEAKER_SCRIPT.md` and the TTS input |
| Deployment is never implied | No screenshot, dashboard or plant photograph is presented as the project's own system; the warning on slide 3 and the limitation slide state the separation |
| Synthetic data is labelled | Slide 7 carries an orange warning box, the caption starts with the generator, and the narration says “it is synthetic” before any model appears |

---

## 5. Build and regeneration

```
.venv/Scripts/python.exe presentation/build/build_charts.py        # charts from results/
.venv/Scripts/python.exe presentation/build/build_presentation.py  # the .pptx
powershell -File presentation/build/render.ps1                     # PDF + PNG renders
.venv/Scripts/python.exe presentation/build/verify_claims.py       # 67 claim checks
.venv/Scripts/python.exe presentation/build/audit_deck.py          # geometry, notes, timing, fonts
.venv/Scripts/python.exe presentation/build/make_audio.py          # narration MP3/WAV
.venv/Scripts/python.exe presentation/build/make_script.py         # script + audio manifest
```

`narration.py` is the only place the spoken text lives. Editing it changes the notes, the script and the audio at once — that is deliberate.
