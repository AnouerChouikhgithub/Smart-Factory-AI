"""Single source of truth for the spoken presentation.

This module drives three deliverables at once, so they cannot drift apart:

* the PowerPoint speaker notes   (build_presentation.py imports it)
* ``SPEAKER_SCRIPT.md``          (make_script.py renders it)
* the narration audio            (make_audio.py speaks it)

Every number quoted in the narration is verified against ``results/`` by
``verify_claims.py``. Nothing here may be reworded without re-running that
script and the audio build.
"""

from __future__ import annotations

WPM = 132  # calibration target for the written estimate

SLIDES: list[dict] = [
    {
        "n": 1,
        "title": "Smart Factory AI",
        "objective": "Open with the question, name the two experiments, promise honesty about limits.",
        "narration": [
            "Good morning. Imagine a factory where a machine can warn you before it fails. That is the idea "
            "behind this project, Smart Factory AI. It contains two independent experiments: one predicts machine "
            "failure from sensor readings, and one forecasts the next temperature of an industrial sensor.",
            "I will show you the data, the models, and, just as importantly, what the results do not prove.",
        ],
        "evidence": "Deck title: two modules, one evaluation discipline.",
        "terms": [
            ("AI4I 2020", "say “A-I-four-I twenty-twenty”, the UCI benchmark name"),
        ],
        "transition": "Let me start with the industrial problem that motivates both experiments.",
    },
    {
        "n": 2,
        "title": "Unplanned downtime starts as a signal nobody watched",
        "objective": "Establish why failure prediction and temperature forecasting are worth doing at all.",
        "narration": [
            "Unplanned downtime is expensive, and it rarely announces itself. A tool wears down, torque drifts, a "
            "bearing heats up, and the line keeps running until something breaks.",
            "In maintenance, a missed failure costs a stopped production line, while a false alarm costs only an "
            "inspection. That asymmetry is why I looked at two signals. The first is the failure itself: can it be "
            "classified from measurements we already record? The second is temperature: it drifts before a fault "
            "becomes visible, and its history carries a trend that a single reading hides. Both matter, but they "
            "need different kinds of model. Both are cheap to measure, and both are already logged on most modern "
            "machines.",
        ],
        "evidence": "Two signals on the slide: the failure event, and the temperature that leads it.",
        "terms": [
            ("torque", "the turning force on the spindle, measured in newton metres"),
        ],
        "transition": "The project is therefore organised as two independent modules, and I will outline them now.",
    },
    {
        "n": 3,
        "title": "Two independent experiments, one shared discipline",
        "objective": "Separate the modules clearly before any result appears.",
        "narration": [
            "Both experiments follow the same discipline: data, preprocessing, model and evaluation. What changes is "
            "the shape of the data.",
            "Module A receives a table, with one row per observation, and returns a binary decision: failure or no "
            "failure. Module B receives a sequence of readings and returns the next temperature value, so it is a "
            "regression problem. That difference is not cosmetic: it changes the model, the loss function and the "
            "metric I report.",
            "One point I want to be precise about: these are two separate studies that share a methodology. They are "
            "not one integrated product, and I will not present them as one. In both cases the evaluation rule is "
            "identical: every decision is made on validation data, and the test set is opened once, at the end.",
        ],
        "evidence": "Module A: 9 configurations. Module B: 4 forecasters. Same four-step discipline.",
        "terms": [
            ("regression", "predicting a number, not a class"),
        ],
        "transition": "Let me start with Module A and the dataset behind it.",
    },
    {
        "n": 4,
        "title": "A clean benchmark with a 3.39 % failure rate",
        "objective": "Explain the dataset, the leakage risk, the split and the imbalance decision.",
        "narration": [
            "Module A starts from the AI4I 2020 predictive maintenance benchmark from UCI: ten thousand observations "
            "and fourteen columns. Only six columns are usable predictors. Of the ten thousand rows, just 339 are "
            "failures, which is 3.39 percent, and that single number drives every decision that follows.",
            "Preparation was a short pipeline. I dropped the row identifiers, and I dropped the five failure-mode "
            "columns, because they describe the failure itself and would leak the answer. Product type was one-hot "
            "encoded, the scaler was fitted on the training split only, and the split was stratified, seventy, "
            "fifteen, fifteen, so validation and test each hold fifty-one failures. Stratification matters here, "
            "because a random split of ten thousand rows can easily leave too few failures to evaluate.",
            "I also tested class weighting and oversampling: both lowered validation F1, so the final model uses no "
            "augmentation, and that choice was made on validation data, not on the test set.",
        ],
        "evidence": "339 / 10,000 = 3.39 %. Imbalance study: validation F1 0.6531 (none) vs 0.6190 (weights) vs "
                    "0.5797 (oversampling).",
        "terms": [
            ("leakage", "information the model would not have at prediction time"),
            ("one-hot encoding", "three product types become three 0/1 columns, giving eight inputs"),
            ("stratified", "each split keeps the same failure rate"),
        ],
        "transition": "With the data fixed, the next question is how much network capacity is actually needed.",
    },
    {
        "n": 5,
        "title": "Three capacities, three learning rates, one selection rule",
        "objective": "Show that capacity is not the bottleneck and that selection was validation-only.",
        "narration": [
            "The network is deliberately small: eight inputs, two dense hidden layers of 64 and 32 units, and a "
            "sigmoid output that gives the probability of failure. I trained nine configurations: three capacities, "
            "161, 2,689 and 11,521 parameters, each with three learning rates.",
            "Look at the chart: seventy times more capacity moves validation accuracy by about one point, from 97 to "
            "98 percent. The limit is the information in six physical features, not the size of the network, and that "
            "is also why accuracy is a poor selector here: nine runs look almost identical at that scale.",
            "So I selected the model on validation F1, where the runs actually separate, and I tuned the threshold "
            "afterwards, on validation probabilities only. The test set was opened once, at the very end.",
        ],
        "evidence": "Selected: MEDIUM, 2,689 parameters, learning rate 0.01, validation F1 0.6742, threshold 0.33.",
        "terms": [
            ("sigmoid", "squashes the output between 0 and 1, read as a probability"),
            ("learning rate", "how far each gradient step moves the weights"),
            ("F1", "harmonic mean of precision and recall"),
        ],
        "transition": "Here is what that single evaluation showed.",
    },
    {
        "n": 6,
        "title": "97.6 % accuracy hides 28 missed failures",
        "objective": "Make the accuracy-versus-recall distinction concrete and memorable.",
        "narration": [
            "This is the result to remember. Test accuracy is 97.6 percent, precision 74 percent, but recall only "
            "45 percent.",
            "Look at the matrix: of 51 real failures, the model detected 23 and missed 28. It raised just eight false "
            "alarms. So it is conservative: usually right, but silent in more than half of the breakdowns that "
            "actually happen.",
            "This is why accuracy misleads on imbalanced data. More than ninety-six percent of the test rows are "
            "healthy, so 1,441 correct healthy predictions dominate the score. Lowering the threshold from 0.5 to "
            "0.33 raised test recall from 39 to 45 percent on the same model: useful, but not a solution.",
            "The card on the right is a real validation row, with 200 minutes of tool wear and 62.5 newton metres of "
            "torque, and the model gives a failure probability of 0.976. That one is correct.",
        ],
        "evidence": "TN 1441 / FP 8 / FN 28 / TP 23. ROC-AUC 0.9665. Validation row UDI 5,062, P(failure) = 0.976.",
        "terms": [
            ("recall", "the share of real failures that were caught"),
            ("precision", "the share of alarms that were real"),
            ("ROC-AUC", "say “R-O-C A-U-C”: ranking quality across all thresholds"),
        ],
        "transition": "That is the tabular problem. Module B is different data entirely.",
    },
    {
        "n": 7,
        "title": "A synthetic sensor with known ground truth",
        "objective": "Be explicit that the series is synthetic, then explain split, scaling and horizon.",
        "narration": [
            "Module B uses a different dataset, and I want to be precise: it is synthetic. The generator was "
            "prescribed: a base of 22 degrees, a daily cycle of six degrees, a weekly cycle of one and a half "
            "degrees, and Gaussian noise with a standard deviation of 0.6. That gives 6,000 readings, one every ten "
            "minutes, about 41 days.",
            "Because the generator is known exactly, I can ask a clean question: can a recurrent network learn "
            "temporal structure, without confusing model error with sensor error?",
            "The split is chronological, seventy, fifteen, fifteen, never shuffled, because a shuffled split would let "
            "the model see the future. Normalisation uses training statistics only. Then a window of 48 readings, eight "
            "hours, predicts the next value.",
        ],
        "evidence": "6,000 readings, 10-minute sampling, σ 0.6 °C, training μ/σ 22.05/4.40 °C, window 48 = 8 h.",
        "terms": [
            ("Gaussian noise", "random error added to the generated signal"),
            ("normalisation", "rescaling with training statistics only, so no future information leaks in"),
        ],
        "transition": "With that setup, four forecasters compete on the same task.",
    },
    {
        "n": 8,
        "title": "From persistence to gating: four forecasters",
        "objective": "Explain the sliding window and why gating helps, before any error number appears.",
        "narration": [
            "Four models compete on the same task. The naive baseline repeats the last measurement, and it is a "
            "serious baseline, because with 0.6 degrees of noise on a smooth daily curve, persistence is already "
            "good.",
            "The multilayer perceptron flattens the 48 readings into a vector: it can learn patterns, but it has no "
            "idea they are ordered in time. The simple recurrent network carries a hidden state across the window, "
            "which is the first real memory. The LSTM adds input, forget and output gates, so it can decide what to "
            "keep, which matters for the phase of a daily cycle.",
            "Note the parameter counts: the simple recurrent network is competitive with about a quarter of the LSTM's "
            "parameters, so the smaller model is doing most of the work with a quarter of the weights. The diagram "
            "shows the mechanism: the window slides forward one measurement at a time, and each step predicts the next "
            "reading.",
        ],
        "evidence": "Parameters: 0 / 3,201 / 1,121 / 4,385. Training identical: 15 epochs, batch 64, Adam, MSE.",
        "terms": [
            ("LSTM", "say “L-S-T-M”: long short-term memory"),
            ("MLP", "multilayer perceptron, a plain feed-forward network"),
            ("gates", "learned switches that decide what the cell keeps or discards"),
        ],
        "transition": "These are the resulting errors.",
    },
    {
        "n": 9,
        "title": "An 8-hour window and LSTM gating give the best forecast",
        "objective": "Report MAE honestly, then show the window study survives a fairness re-check.",
        "narration": [
            "At a window of 48, every network beats persistence. Naive error is 0.7264 degrees, the MLP reaches "
            "0.5689, the simple recurrent network 0.5551, and the LSTM 0.5226. Recurrence helps, and the LSTM is "
            "about 28 percent better than repeating the last value.",
            "I want to be honest about the size: these are tenths of a degree, and the noise floor is 0.6, so the "
            "useful story is the ranking and the relative gain, not the absolute number.",
            "The second chart is the window study: one hour is too short to locate the daily cycle, twenty-four hours "
            "dilutes the most recent readings, and eight hours wins for both networks.",
            "There is also a fairness subtlety. Each window is scored on a different number of targets, so I rescored "
            "all three on the same 756 timestamps. The ranking did not change, so the conclusion is not an artefact "
            "of the evaluation.",
        ],
        "evidence": "Window 48 test MAE: naive 0.7264, MLP 0.5689, SimpleRNN 0.5551, LSTM 0.5226 °C. Common-target "
                    "re-check: LSTM 0.6497 / 0.5265 / 0.5338 °C vs naive 0.7281 °C.",
        "terms": [
            ("MAE", "mean absolute error, in degrees Celsius here"),
            ("common-target", "rescoring all windows on the same 756 timestamps"),
        ],
        "transition": "Let me put the two modules side by side.",
    },
    {
        "n": 10,
        "title": "The structure of the problem picks the model",
        "objective": "Deliver the synthesis: architecture follows data structure, discipline is constant.",
        "narration": [
            "Putting the two modules side by side is, for me, the real lesson.",
            "The ANN receives a table with no inherent order, so the right tool is a feed-forward network, the "
            "question is classification, and the metrics are F1 and recall rather than accuracy. The RNN receives a "
            "sequence, where the order is the information, so the right tool is recurrence, the question is "
            "regression, and the metric is mean absolute error in degrees.",
            "The architecture was not chosen because it is fashionable; it was chosen because it matches the data. A "
            "sequence flattened into a table is not a table; it is a sequence with its order deleted. And the discipline "
            "is identical in both cases: no leakage, decisions on validation, one final test evaluation.",
        ],
        "evidence": "Side-by-side table: task, input, output, data, metric, key result.",
        "terms": [
            ("feed-forward", "no recurrence: each input row is processed independently"),
        ],
        "transition": "Which brings me to the limits of what I can claim.",
    },
    {
        "n": 11,
        "title": "What this work does — and does not — prove",
        "objective": "State every limitation before the audience finds it.",
        "narration": [
            "Every result has a boundary, and I would rather state them myself.",
            "The ANN misses more than half of the failures, and that is a real limitation. Everything here is a single "
            "seed, so I cannot quote confidence intervals, and small differences should not be over-read. The "
            "temperature data is synthetic and stationary: it shows whether recurrence learns temporal structure, "
            "which was the question, but it says nothing about a plant where sensors drift.",
            "The probabilities are not calibrated, so 0.33 is a ranking threshold, not a trustworthy probability. And "
            "there is no cost model and no deployment trial. The next steps follow directly: real sensor histories, "
            "multiple seeds, cost-sensitive thresholds, calibration and per-failure-mode models.",
        ],
        "evidence": "Five limitations, five next steps. Nothing here is deployed or production-ready.",
        "terms": [
            ("calibration", "making a predicted probability match observed frequency"),
            ("seed", "the random initialisation; one seed gives no spread estimate"),
        ],
        "transition": "Let me close with what I take away.",
    },
    {
        "n": 12,
        "title": "What the two experiments taught me",
        "objective": "Three defensible conclusions, one closing sentence.",
        "narration": [
            "Three things stayed with me. First, evaluation design matters more than architecture: the most useful "
            "improvement came from the decision threshold, not from a bigger network.",
            "Second, the model should follow the data, because a table of independent rows and a sequence of readings "
            "are different problems.",
            "Third, honest reporting is part of the result. 97.6 percent accuracy and 45 percent recall describe the "
            "same classifier, and only one of those numbers tells a maintenance team what to expect.",
        ],
        "evidence": "Threshold 0.5 → 0.33 moved test recall 39.2 % → 45.1 %; 70× capacity moved accuracy ~1 point.",
        "terms": [],
        "transition": "Thank you — I am happy to take your questions.",
    },
    {
        "n": 13,
        "title": "Thank you",
        "objective": "Close cleanly and invite questions.",
        "narration": [
            "Thank you for your attention. In one sentence: I built two models, and the most valuable part of the work "
            "was measuring them honestly. I am happy to take your questions.",
        ],
        "evidence": "Closing slide only.",
        "terms": [],
        "transition": "",
    },
]


def words(slide: dict) -> int:
    return sum(len(p.split()) for p in slide["narration"])


def spoken(slide: dict) -> str:
    """Plain text for the speech synthesiser: paragraphs separated by blank lines."""
    return "\n\n".join(slide["narration"])


def estimate_seconds(slide: dict) -> float:
    return words(slide) * 60.0 / WPM


def total_words() -> int:
    return sum(words(s) for s in SLIDES)


def notes_text(slide: dict) -> str:
    """Speaker notes exactly as they appear in the .pptx."""
    lines = [
        f"SLIDE {slide['n']} — {slide['title']}",
        f"OBJECTIVE — {slide['objective']}",
        "",
        *slide["narration"],
        "",
        f"EVIDENCE ON SCREEN — {slide['evidence']}",
    ]
    if slide["terms"]:
        lines.append("TERMS — " + " · ".join(f"{t}: {d}" for t, d in slide["terms"]))
    if slide["transition"]:
        lines.append(f"TRANSITION — {slide['transition']}")
    return "\n".join(lines)


if __name__ == "__main__":
    total = total_words()
    print(f"{len(SLIDES)} slides, {total} spoken words, ~{total / WPM:.1f} min")
    for s in SLIDES:
        print(f"  {s['n']:02d}  {words(s):3d} w  {estimate_seconds(s):5.1f} s  {s['title']}")
