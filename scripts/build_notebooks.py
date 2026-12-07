"""Generate the six project notebooks.

The notebooks contain only presentation logic: every computation is delegated
to the reusable modules under ``src/`` so training code is never duplicated.

Run:  python scripts/build_notebooks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)

SETUP = """\
import sys, warnings
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
from src.config import CFG, DIRS, SEED, ensure_dirs, save_json, set_global_seeds
ensure_dirs(); set_global_seeds(SEED)
import numpy as np, pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)
from IPython.display import Image, display, Markdown
print("Project root:", ROOT)
print("Seed:", SEED)
"""


def build(title: str, cells: list) -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = [nbf.v4.new_markdown_cell(f"# {title}")] + cells
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Smart Factory AI",
            "language": "python",
            "name": "smartfactory-ai",
        },
        "language_info": {"name": "python"},
    }
    return notebook


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(source: str):
    return nbf.v4.new_code_cell(source)


def save(notebook, filename: str) -> Path:
    path = NB_DIR / filename
    nbf.write(notebook, path)
    return path


# ---------------------------------------------------------------------------
# 01 - ANN data exploration
# ---------------------------------------------------------------------------
nb1 = build(
    "01 - ANN : Exploration du dataset AI4I 2020 (Predictive Maintenance)",
    [
        md(
            "**Objectif.** Présenter la source des données, le nombre d'échantillons, "
            "les variables d'entrée et la variable cible, puis analyser le nettoyage nécessaire.\n\n"
            "**Source** : UCI Machine Learning Repository, *AI4I 2020 Predictive Maintenance "
            "Dataset*, https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
        ),
        code(SETUP),
        md("## 1. Chargement du dataset officiel"),
        code(
            """from src.data.load_ann_data import download_dataset, dataset_overview, select_features, TARGET
raw = download_dataset()
overview = dataset_overview(raw)
save_json(overview, DIRS["results_ann"] / "dataset_overview.json")
print(f"Échantillons : {overview['n_samples']}  |  Colonnes : {overview['n_columns']}")
print(f"Cible : {overview['target']}  ->  {overview['target_distribution']}")
raw.head()"""
        ),
        md("## 2. Dimensions, types et valeurs manquantes"),
        code(
            """summary = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "missing": raw.isna().sum(),
    "unique": raw.nunique(),
})
print("Dimensions :", raw.shape)
print("Valeurs manquantes totales :", int(raw.isna().sum().sum()))
print("Doublons (hors UDI) :", int(raw.drop(columns=["UDI"]).duplicated().sum()))
summary"""
        ),
        md("## 3. Statistiques descriptives"),
        code("raw.describe().T.round(3)"),
        md(
            "## 4. Sélection des variables d'entrée\n\n"
            "Exclus : `UDI` et `Product ID` (identifiants), `TWF/HDF/PWF/OSF/RNF` "
            "(étiquettes de mode de panne => fuite de données), et la cible elle-même."
        ),
        code(
            """features = select_features(raw)
excluded = [c for c in raw.columns if c not in features and c != TARGET]
print("Variables d'entrée :", features)
print("Colonnes exclues :", excluded)"""
        ),
        md("## 5. Équilibre des classes (déséquilibre fort)"),
        code(
            """counts = raw[TARGET].value_counts().sort_index()
rates = raw[TARGET].value_counts(normalize=True).sort_index()
pd.DataFrame({"effectif": counts, "proportion": (rates * 100).round(2)})"""
        ),
        md("## 6. Distribution des variables catégorielles et corrélations"),
        code(
            """raw["Type"].value_counts().to_frame("effectif")"""
        ),
        code(
            """raw[CFG["ann"]["numerical_features"] + [TARGET]].corr().round(3)"""
        ),
        md("## 7. Valeurs extrêmes (outliers) - détection IQR"),
        code(
            """rows = []
for col in CFG["ann"]["numerical_features"]:
    q1, q3 = raw[col].quantile([0.25, 0.75]); iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((raw[col] < low) | (raw[col] > high)).sum())
    rows.append({"variable": col, "borne_basse": round(low, 2), "borne_haute": round(high, 2),
                 "n_outliers": n_out, "pct": round(100 * n_out / len(raw), 2)})
pd.DataFrame(rows)"""
        ),
        md("## 8. Nettoyage et rapport"),
        code(
            """from src.preprocessing.ann_preprocessing import clean_dataset
cleaned, report = clean_dataset(raw)
save_json(report, DIRS["results_ann"] / "cleaning_report.json")
report"""
        ),
        md("## 9. Figures sauvegardées dans `results/ann/figures/`"),
        code(
            """from src.evaluation.plots import (plot_numeric_distributions, plot_categorical,
    plot_target_balance, plot_correlation_matrix, plot_outliers)
numerical = CFG["ann"]["numerical_features"]
paths = [
    plot_numeric_distributions(raw, numerical),
    plot_categorical(raw),
    plot_target_balance(raw, TARGET),
    plot_correlation_matrix(raw, numerical, TARGET),
    plot_outliers(raw, numerical),
]
for p in paths:
    print(p)
display(Image(filename=str(paths[2])))
display(Image(filename=str(paths[3])))"""
        ),
        md(
            "**Conclusion.** 10 000 mesures, aucune valeur manquante, aucun doublon. "
            "Le taux de panne est de 3,39 %, ce qui impose une stratégie de gestion du "
            "déséquilibre (étudiée dans le notebook 02 et documentée dans `results/ann/`)."
        ),
    ],
)
save(nb1, "01_ANN_Data_Exploration.ipynb")

# ---------------------------------------------------------------------------
# 02 - ANN training
# ---------------------------------------------------------------------------
nb2 = build(
    "02 - ANN : Prétraitement, architectures et entraînement",
    [
        md(
            "**Objectif.** Construire le pipeline de prétraitement (split stratifié 70/15/15, "
            "encodage et standardisation ajustés sur le train uniquement), analyser le "
            "déséquilibre, puis entraîner le réseau sélectionné."
        ),
        code(SETUP),
        md("## 1. Split stratifié 70 / 15 / 15"),
        code(
            """from src.data.load_ann_data import download_dataset, TARGET
from src.preprocessing.ann_preprocessing import (clean_dataset, split_dataset,
    prepare, save_splits, distribution)
cleaned, cleaning_report = clean_dataset(download_dataset())
splits = split_dataset(cleaned, seed=SEED)
save_splits(splits, DIRS["data_processed"] / "ann_splits")
print(splits.summary())"""
        ),
        md(
            "## 2. Encodage + standardisation (ajustés sur le train uniquement)\n\n"
            "`ColumnTransformer` : OneHotEncoder sur `Type`, StandardScaler sur les variables "
            "physiques. Le `fit` n'utilise **que** `splits.train`."
        ),
        code(
            """prepared = prepare(splits)
save_json(prepared.describe(), DIRS["results_ann"] / "splits_overview.json")
print("Dimension d'entrée après encodage :", prepared.input_dim)
print("Colonnes :", prepared.feature_names)
print({k: v.shape for k, v in {"X_train": prepared.X_train, "X_val": prepared.X_val,
                               "X_test": prepared.X_test}.items()})
# Vérification : les statistiques du train après transformation
print("Moyenne (train, variables numériques) :", prepared.X_train[:, 3:].mean(axis=0).round(6))
print("Écart-type (train, variables numériques) :", prepared.X_train[:, 3:].std(axis=0).round(6))"""
        ),
        md("## 3. Analyse du déséquilibre et choix de la stratégie"),
        code(
            """from src.ann.experiments import run_imbalance_study
imbalance = run_imbalance_study(prepared, seed=SEED)
pd.DataFrame(imbalance["comparison"])[["strategy","val_accuracy","val_precision","val_recall","val_f1"]].round(4)"""
        ),
        code(
            """print("Stratégie retenue (validation uniquement) :", imbalance["selected_strategy"])
display(Image(filename=str(DIRS["figures_ann"] / "07_oversampling_before_after.png")))"""
        ),
        md(
            "Le ré-échantillonnage n'est appliqué qu'au jeu d'entraînement ; validation et test "
            "restent inchangés (3,4 % de pannes)."
        ),
        md("## 4. Les trois architectures ANN (`model.summary()`)"),
        code(
            """from src.ann.models import ARCHITECTURES, build_ann
for name, units in ARCHITECTURES.items():
    model = build_ann(prepared.input_dim, units, name)
    print(f"===== {name} : {units} =====")
    model.summary()
    print("Paramètres entraînables :", model.count_params())
    print()"""
        ),
        md("## 5. Entraînement du modèle sélectionné"),
        code(
            """from src.ann.train import run_experiment
selected = __import__("json").load(open(DIRS["results_ann"] / "selected_model.json"))
print(selected)
record = run_experiment(prepared, architecture=selected["architecture"],
                        learning_rate=selected["learning_rate"],
                        strategy=selected["strategy"], seed=SEED)
print("Paramètres :", record["n_parameters"], "| époques :", record["epochs_run"],
      "| best epoch :", record["best_epoch"])
print("Temps d'entraînement (s) :", round(record["training_time_seconds"], 2))"""
        ),
        code(
            """from src.evaluation.plots import plot_training_curves
p = plot_training_curves(record["_history"],
    f"{selected['architecture']} - lr={selected['learning_rate']}", "08_training_curves_best.png")
display(Image(filename=str(p)))
pd.DataFrame(record["_history"]).head()"""
        ),
        md("## 6. Évaluation de validation (phase de développement)"),
        code(
            """pd.Series({k: v for k, v in record["val_metrics"].items()
            if k != "confusion_matrix"}).to_frame("validation")"""
        ),
        md(
            "Le choix du modèle repose **uniquement** sur la validation et aucune métrique de "
            "test n'est calculée pendant la phase de développement (`calculate_test=False`). "
            "Le test n'est évalué qu'une seule fois, après sélection du modèle **et** du seuil "
            "de décision (voir notebook 03 et `results/ann/final_evaluation.json`)."
        ),
    ],
)
save(nb2, "02_ANN_Training.ipynb")

# ---------------------------------------------------------------------------
# 03 - ANN experiments
# ---------------------------------------------------------------------------
nb3 = build(
    "03 - ANN : Expériences (3 architectures x 3 learning rates)",
    [
        md(
            "**Objectif.** Exécuter les 9 expériences obligatoires, comparer performance et "
            "complexité, sélectionner sur la validation, puis évaluer sur le test."
        ),
        code(SETUP),
        md("## 1. Préparation identique pour toutes les expériences"),
        code(
            """from src.data.load_ann_data import download_dataset
from src.preprocessing.ann_preprocessing import clean_dataset, split_dataset, prepare
from src.ann.experiments import run_learning_rate_grid, format_comparison_table, select_best
cleaned, _ = clean_dataset(download_dataset())
prepared = prepare(split_dataset(cleaned, seed=SEED))
strategy = __import__("json").load(open(DIRS["results_ann"] / "imbalance_strategy.json"))["selected_strategy"]
print("Stratégie de déséquilibre :", strategy, "| dimension d'entrée :", prepared.input_dim)"""
        ),
        md(
            "## 2. Exécution des 9 expériences\n\n"
            "Adam + binary cross-entropy, batch 32, early stopping sur `val_loss` "
            "(patience 15, max 300 époques), seeds fixées."
        ),
        code(
            """experiments = run_learning_rate_grid(prepared, strategy=strategy, seed=SEED)
table = format_comparison_table(experiments)
tables_dir = DIRS["results_ann"] / "tables"; tables_dir.mkdir(parents=True, exist_ok=True)
table.to_csv(tables_dir / "ann_experiment_summary.csv", index=False)
table"""
        ),
        md("## 3. Validation Accuracy vs nombre de paramètres"),
        code(
            """display(Image(filename=str(DIRS["figures_ann"] / "09_params_vs_val_accuracy.png")))
display(Image(filename=str(DIRS["figures_ann"] / "13_experiment_heatmap.png")))"""
        ),
        md(
            "## 4. Sélection du modèle opérationnel (validation seulement)\n\n"
            "Critère principal : **F1 de la classe panne sur la validation**, puis rappel, "
            "puis exactitude, puis perte de validation. L'exactitude seule est inadaptée : "
            "prédire toujours « pas de panne » donne déjà 96,6 %. Le modèle mené par "
            "l'exactitude est affiché à côté pour comparaison."
        ),
        code(
            """best = select_best(experiments)
save_json(best, DIRS["results_ann"] / "selected_model.json")
pd.DataFrame([
    {"règle": "F1 validation (retenu)", **{k: best[k] for k in ("architecture", "learning_rate", "val_accuracy", "val_precision", "val_recall", "val_f1")}},
    {"règle": "exactitude (comparaison)", **{k: best["accuracy_leading"][k] for k in ("architecture", "learning_rate", "val_accuracy", "val_precision", "val_recall", "val_f1")}},
]).round(4)"""
        ),
        md("## 5. Démonstration sur une instance réelle de validation"),
        code(
            """from src.ann.evaluate import final_evaluation
summary = final_evaluation(prepared, experiments, seed=SEED)
import json
demo = json.loads((DIRS["results_ann"] / "validation_prediction.json").read_text(encoding="utf-8"))
print("Indice validation :", demo["validation_index"], "| UDI :", demo["UDI"])
print("Valeurs réelles :", demo["raw_feature_values"])
print("Vérité terrain :", demo["ground_truth_label"])
print("Classe prédite :", demo["predicted_label"])
print(f"P(panne) = {demo['probability_failure']:.4f}  |  P(pas de panne) = {demo['probability_no_failure']:.4f}")
print("Prédiction correcte :", demo["correct"])"""
        ),
        md("## 6. Évaluation finale sur le test"),
        md(
            "Le seuil de décision a été choisi **sur les probabilités de validation** "
            "(F1 maximal), jamais sur le test. Il est relu depuis les métadonnées du modèle "
            "et appliqué tel quel à l'évaluation finale unique."
        ),
        code(
            """from src.ann.evaluate import load_saved_model, load_saved_preprocessor
import json
model = load_saved_model(); preprocessor = load_saved_preprocessor()
metadata = json.loads((DIRS["models_ann"] / "training_config.json").read_text(encoding="utf-8"))
threshold = float(metadata["decision_threshold"])
print("Seuil retenu (validation) :", threshold)
print("Métriques de validation au seuil :", metadata["validation_metrics"]["f1"])
prob_test = model.predict(prepared.X_test, verbose=0).ravel()
from src.evaluation.metrics import binary_metrics, classification_report_dict
final = binary_metrics(prepared.y_test, prob_test, threshold=threshold)
pd.Series({k: v for k, v in final.items() if k != "confusion_matrix"}).to_frame("test")"""
        ),
        code(
            """pd.DataFrame(classification_report_dict(prepared.y_test, prob_test, threshold=threshold)).T.round(3)"""
        ),
        code(
            """for name in ("10_confusion_matrix.png", "11_roc_curve.png", "12_probability_distribution.png"):
    display(Image(filename=str(DIRS["figures_ann"] / name)))"""
        ),
        md(
            "**Lecture.** Le dataset est fortement déséquilibré : un seuil de 0,5 favorise "
            "la précision et laisse passer de nombreuses pannes. Le seuil retenu sur la "
            "validation déplace ce compromis vers le rappel, au prix de quelques fausses "
            "alertes. Les deux points de fonctionnement sont reportés (seuil retenu et 0,5) "
            "pour rendre le compromis explicite plutôt que de le masquer."
        ),
    ],
)
save(nb3, "03_ANN_Experiments.ipynb")

# ---------------------------------------------------------------------------
# 04 - RNN temperature data
# ---------------------------------------------------------------------------
nb4 = build(
    "04 - RNN : Données de température (génération, split chronologique, fenêtres)",
    [
        md(
            "**Objectif.** Reproduire exactement la formule du sujet, découper la série en "
            "70/15/15 **chronologique**, normaliser avec les statistiques du train, construire "
            "les fenêtres glissantes et calculer la baseline naïve."
        ),
        code(SETUP),
        md("## 1. Génération de la série (formule du sujet, à l'identique)"),
        code(
            """from src.data.temperature import generate_series, generate_and_save
frame = generate_and_save()
serie = generate_series()
print("N =", len(serie))
print("5 premières valeurs :", serie[:5].round(4))
print(f"min={serie.min():.3f}  max={serie.max():.3f}  mean={serie.mean():.3f}  std={serie.std():.3f}")
frame.head()"""
        ),
        md("## 2. Découpage chronologique 70 % / 15 % / 15 %"),
        code(
            """from src.preprocessing.rnn_preprocessing import chronological_split, fit_normalization
train_s, val_s, test_s = chronological_split(serie)
print("train :", len(train_s), "| validation :", len(val_s), "| test :", len(test_s))
print("Continuité temporelle :", np.allclose(train_s, serie[:4200]),
      np.allclose(val_s, serie[4200:5100]), np.allclose(test_s, serie[5100:]))"""
        ),
        md("## 3. Normalisation calculée sur l'entraînement uniquement"),
        code(
            """norm = fit_normalization(train_s)
train_z, val_z, test_z = norm.transform(train_s), norm.transform(val_s), norm.transform(test_s)
print(f"mu (train) = {norm.mean:.4f}   sigma (train) = {norm.std:.4f}")
print(f"moyenne train normalisée = {train_z.mean():.6f}  écart-type = {train_z.std():.6f}")"""
        ),
        md(
            "## 4. Fenêtres glissantes (fonction `fenetrer` complétée)\n\n"
            "48 mesures = 8 heures d'historique ; horizon = la mesure suivante (10 minutes)."
        ),
        code(
            """from src.preprocessing.rnn_preprocessing import fenetrer, build_rnn_data, describe_windowing
X_demo, y_demo = fenetrer(np.arange(10.0), fenetre=3)
print("Démo  :", X_demo.shape, y_demo.shape, "| X[0] =", X_demo[0].ravel(), "| y[0] =", y_demo[0])
data = build_rnn_data(serie, window=48)
import json; print(json.dumps(describe_windowing(data), indent=2, ensure_ascii=False))"""
        ),
        md("## 5. Baseline naïve"),
        code(
            """from src.preprocessing.rnn_preprocessing import naive_forecast_mae
mae_naive = naive_forecast_mae(data.X_test, data.y_test)
print(f"MAE baseline naïve (normalisée) : {mae_naive:.4f}")
print(f"MAE baseline naïve (°C)         : {mae_naive * data.normalization.std:.4f}")"""
        ),
        md("## 6. Visualisation de la série et des splits"),
        code(
            """from src.evaluation.plots import plot_temperature_series, plot_first_days
from src.rnn.experiments import _split_indices
plot_temperature_series(serie, _split_indices(data))
plot_first_days(serie)
display(Image(filename=str(DIRS["figures_rnn"] / "01_temperature_series.png")))
display(Image(filename=str(DIRS["figures_rnn"] / "02_first_week_zoom.png")))"""
        ),
        md(
            "**Note méthodologique.** Les fenêtres sont construites à l'intérieur de chaque "
            "sous-ensemble : aucune fenêtre ne contient d'observation d'un autre sous-ensemble "
            "et aucune cible ne franchit une frontière (chaque split perd `fenetre` échantillons)."
        ),
        md(
            "**Conclusion.** La série est reproduite à l'identique (6 000 mesures, graine 42), "
            "le découpage est strictement chronologique (4 200 / 900 / 900) et la "
            "normalisation n'utilise que les statistiques du train (mu = 22,0530 ; "
            "sigma = 4,4029). Les fenêtres de 48 mesures donnent 4 152 / 852 / 852 "
            "échantillons et la baseline naïve sert de référence pour le notebook 05."
        ),
    ],
)
save(nb4, "04_RNN_Temperature_Data.ipynb")

# ---------------------------------------------------------------------------
# 05 - RNN training
# ---------------------------------------------------------------------------
nb5 = build(
    "05 - RNN : MLP vs SimpleRNN vs LSTM (comparaison obligatoire)",
    [
        md(
            "**Objectif.** Entraîner les trois architectures prescrites (15 époques, batch 64, "
            "validation fournie) et comparer paramètres et MAE de test avec la baseline naïve."
        ),
        code(SETUP),
        md("## 1. Données et fenêtres (FENETRE = 48)"),
        code(
            """from src.data.temperature import generate_series
from src.preprocessing.rnn_preprocessing import build_rnn_data, naive_forecast_mae
serie = generate_series()
data = build_rnn_data(serie, window=48)
print("X_train", data.X_train.shape, "| X_val", data.X_val.shape, "| X_test", data.X_test.shape)
print(f"mu={data.normalization.mean:.4f} sigma={data.normalization.std:.4f}")"""
        ),
        md("## 2. Les trois modèles (`model.summary()`)"),
        code(
            """from src.rnn.models import build_series_model
for kind in ("MLP", "SimpleRNN", "LSTM"):
    m = build_series_model(kind, 48)
    m.summary()
    print(f"{kind}: {m.count_params():,} paramètres\\n")"""
        ),
        md("## 3. Entraînement et comparaison"),
        code(
            """from src.rnn.experiments import run_model_comparison
comparison = run_model_comparison(data, seed=SEED)
comparison[["model", "parameters", "test_mae", "test_mae_celsius", "train_mae", "val_mae"]].round(4)"""
        ),
        md("## 4. Courbes d'entraînement et prédictions"),
        code(
            """for name in ("03_training_curves_MLP.png", "03_training_curves_SimpleRNN.png",
             "03_training_curves_LSTM.png"):
    display(Image(filename=str(DIRS["figures_rnn"] / name)))"""
        ),
        code(
            """for name in ("04_actual_vs_predicted_MLP.png", "04_actual_vs_predicted_SimpleRNN.png",
             "04_actual_vs_predicted_LSTM.png"):
    display(Image(filename=str(DIRS["figures_rnn"] / name)))"""
        ),
        md("## 5. Tableau final demandé par le sujet"),
        code(
            """final = comparison[["model", "parameters", "test_mae"]].copy()
final.columns = ["Modèle", "Paramètres", "MAE test"]
final"""
        ),
        md(
            "**Lecture.** Les modèles récurrents exploitent l'ordre de la séquence : le LSTM "
            "capture la dynamique journalière mieux que le MLP qui reçoit la fenêtre aplatie. "
            "Tous battent la baseline naïve, ce qui valide l'apprentissage."
        ),
    ],
)
save(nb5, "05_RNN_Training.ipynb")

# ---------------------------------------------------------------------------
# 06 - RNN window experiments
# ---------------------------------------------------------------------------
nb6 = build(
    "06 - RNN : Influence de la taille de fenêtre (6 / 48 / 144)",
    [
        md(
            "**Objectif.** Faire varier `FENETRE` (6, 48 puis 144 mesures) et relever la MAE de "
            "test du MLP et du LSTM, en conservant strictement le split chronologique et la "
            "normalisation calculée sur le train."
        ),
        code(SETUP),
        md("## 1. Exécution des expériences de fenêtre"),
        code(
            """from src.data.temperature import generate_series
from src.rnn.experiments import run_window_experiments
serie = generate_series()
windows = run_window_experiments(serie, windows=[6, 48, 144], seed=SEED)
windows.round(4)"""
        ),
        md("## 2. Tableau de synthèse (MAE par fenêtre et par modèle)"),
        code(
            """pivot = windows.pivot(index="window", columns="model", values="test_mae").round(4)
pivot.index = [f"{w} mesures ({w*10//60} h)" for w in pivot.index]
pivot"""
        ),
        code(
            """display(Image(filename=str(DIRS["figures_rnn"] / "05_window_experiments.png")))"""
        ),
        md("## 3. Prédictions pour chaque taille de fenêtre"),
        code(
            """for w in (6, 48, 144):
    for kind in ("MLP", "LSTM"):
        display(Image(filename=str(DIRS["figures_rnn"] / f"05_window{w}_{kind}.png")))"""
        ),
        md(
            "**Lecture.** Une fenêtre trop courte (6 mesures = 1 h) ne contient pas assez "
            "d'information sur la phase du cycle ; une fenêtre de 144 mesures (24 h) couvre "
            "un cycle complet mais dilue les mesures les plus récentes. Les résultats "
            "chiffrés ci-dessus sont ceux réellement obtenus."
        ),
        md(
            "## 4. Analyse de robustesse : cibles de test communes\n\n"
            "Les fenêtres construites indépendamment dans chaque split donnent un nombre de "
            "prédictions de test différent (900 − fenêtre). Pour comparer rigoureusement les "
            "MAE, on évalue ensuite toutes les tailles de fenêtre sur **les mêmes** "
            "horodatages cibles : ceux que la plus grande fenêtre peut atteindre sans sortir "
            "du split de test. Cette analyse est **supplémentaire** ; elle ne remplace pas "
            "l'expérience prescrite ci-dessus."
        ),
        code(
            """from src.rnn.experiments import run_common_target_window_experiments
common = run_common_target_window_experiments(serie, windows=[6, 48, 144], seed=SEED)
common[["window", "model", "parameters", "test_mae", "test_mae_celsius", "n_test_samples"]].round(4)"""
        ),
        code(
            """display(Image(filename=str(DIRS["figures_rnn"] / "09_common_target_window_experiments.png")))"""
        ),
        md(
            "**Conclusion.** La fenêtre de 48 mesures (8 h) reste la meilleure pour le MLP "
            "et le LSTM, devant 144 puis 6 mesures. L'analyse à cibles communes confirme "
            "ce classement sur des horodatages identiques, ce qui montre que la conclusion "
            "ne dépend pas du nombre de prédictions propre à chaque fenêtre. L'expérience "
            "prescrite (§1–3) reste la référence ; §4 est une analyse supplémentaire."
        ),
    ],
)
save(nb6, "06_RNN_Window_Experiments.ipynb")

print("Notebooks written to", NB_DIR)
for path in sorted(NB_DIR.glob("*.ipynb")):
    print(" -", path.name)
