"""Incertitude de l'agent DQN (pôle 1) et du classifieur de logs (pôle 2)."""
import numpy as np

from src.agent.loader import load_windows

LOG_THRESHOLD = 0.80  # en dessous, le classifieur de logs est jugé hésitant
DQN_QUANTILE = 0.25   # les 25 % de plus petits écarts sont jugés hésitants


def q_margin(q_values):
    """Écart entre les deux meilleures valeurs Q : plus il est petit, plus l'agent hésite."""
    second, best = np.sort(q_values)[-2:]
    return float(best - second)


def dqn_threshold(windows, quantile=DQN_QUANTILE):
    return float(np.quantile([q_margin(w.metric.q_values) for w in windows], quantile))


def assess(window, margin_threshold, log_threshold=LOG_THRESHOLD):
    """Résume l'incertitude d'une fenêtre."""
    margin = q_margin(window.metric.q_values)
    reliable = [i for i in window.anomalies if i.confidence >= log_threshold]
    return {
        "timestamp": window.metric.timestamp,
        "q_margin": margin,
        "dqn_hesitant": margin <= margin_threshold,
        "reliable_anomalies": len(reliable),
        "doubtful_logs": sum(i.confidence < log_threshold for i in window.incidents),
        "trigger_agent": bool(window.metric.saturated and reliable),
    }


if __name__ == "__main__":
    windows = load_windows()
    threshold = dqn_threshold(windows)
    results = [assess(w, threshold) for w in windows]
    margins = [r["q_margin"] for r in results]

    print(f"Écart Q (médiane)        : {np.median(margins):.4f}")
    print(f"Seuil d'hésitation DQN   : {threshold:.4f}")
    print("Fenêtres DQN hésitant    :", sum(r["dqn_hesitant"] for r in results))
    print("Logs douteux             :", sum(r["doubtful_logs"] for r in results))
    print("Déclenchements de l'agent:", sum(r["trigger_agent"] for r in results))
