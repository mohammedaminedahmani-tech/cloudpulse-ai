"""Évaluation du pôle 3 : calibration, incertitude et sensibilité du seuil."""
import csv
from pathlib import Path

import numpy as np

from src.agent.loader import load_windows
from src.agent.uncertainty import LOG_THRESHOLD, assess, dqn_threshold
from src.logs.calibration import ece

DATA = Path("data/logs")
REPORT = Path("docs/pole3/evaluation.md")
THRESHOLDS = [0.60, 0.70, 0.80, 0.90, 0.95]


def load_truth(folder=DATA):
    """Vraies étiquettes (0 normal, 1 anomalie) des logs de test."""
    truth = {}
    for task in "AB":
        with open(Path(folder) / f"task_{task}_test.csv", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                truth[row["text"]] = int(row["label"])
    return truth


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def rate(values):
    return f"{np.mean(values):.1%}" if len(values) else "-"


def build_report():
    windows = load_windows()
    truth = load_truth()
    logs = [i for w in windows for i in w.incidents]
    y = np.array([truth[i.log_text] for i in logs])
    probs = np.array([[1 - i.anomaly_score, i.anomaly_score] for i in logs])
    wrong = probs.argmax(1) != y
    conf = probs.max(1)

    thresholds = []
    for t in THRESHOLDS:
        doubtful = conf < t
        triggers = sum(assess(w, 0.0, t)["trigger_agent"] for w in windows)
        thresholds.append([
            f"{t:.2f}", int(doubtful.sum()), rate(wrong[doubtful]), rate(wrong[~doubtful]),
            f"{int(wrong[doubtful].sum())}/{int(wrong.sum())}", triggers,
        ])

    margin = dqn_threshold(windows)
    states = [assess(w, margin) for w in windows]
    dqn = []
    for name, flag in [("Hésitant", True), ("Sûr", False)]:
        sat = [w.metric.saturated for w, s in zip(windows, states) if s["dqn_hesitant"] == flag]
        dqn.append([name, len(sat), int(sum(sat)), rate(sat)])

    return "\n\n".join([
        "# Évaluation du pôle 3",
        "## Classifieur de logs (flux)",
        f"- Logs : {len(logs)}\n- Exactitude : {1 - wrong.mean():.3f}\n"
        f"- ECE (10 tranches) : {ece(probs, y):.3f}",
        f"## Sensibilité du seuil de confiance (actuel : {LOG_THRESHOLD:.2f})",
        table(["Seuil", "Logs douteux", "Erreur si douteux", "Erreur si sûr",
               "Erreurs repérées", "Déclenchements"], thresholds),
        "## Hésitation du DQN et saturation",
        table(["Agent", "Fenêtres", "Saturées", "Taux de saturation"], dqn),
        "Les logs sont associés aux fenêtres par simulation : ces chiffres ne montrent "
        "pas de lien réel entre charge et logs.",
    ]) + "\n"


if __name__ == "__main__":
    report = build_report()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(report)
