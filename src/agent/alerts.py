"""Alertes finales : plan de l'agent + explication XAI + niveau de criticité."""
import json
from pathlib import Path

from src.agent.loader import load_windows

PLANS = Path("data/stream/remediations.jsonl")
EXPLANATIONS = Path("data/stream/explanations.jsonl")
OUTPUT = Path("data/stream/alerts.jsonl")
MARGIN = 0.05    # écart minimal avec le retrait au hasard
MIN_DROP = 0.10  # baisse minimale pour juger une explication


def fidelity(explanation):
    """L'explication fait-elle mieux qu'un retrait au hasard ?"""
    top, rand = explanation["drop_top"], explanation["drop_random"]
    if top < rand - MARGIN:
        return "non fidèle"
    if top >= MIN_DROP and top > rand + MARGIN:
        return "fidèle"
    return "peu concluante"


def criticality(servers_to_add, confidence, anomalies):
    """Règle à points : déficit de capacité, confiance du log, nombre d'anomalies."""
    points = (2 if servers_to_add >= 3 else 1) + (confidence >= 0.95) + (anomalies >= 2)
    if points >= 4:
        return "critique"
    return "élevée" if points == 3 else "modérée"


def build_alert(plan, explanation, anomalies):
    status = fidelity(explanation)
    evidence = [e["part"] for e in explanation["important"] if e["drop"] >= MIN_DROP]
    reasons = list(plan["review_reasons"])
    if status != "fidèle":
        reasons.append(f"explication {status}")
    return {
        **plan,
        "criticality": criticality(plan["servers_to_add"], plan["log_confidence"], anomalies),
        "anomalies_in_window": anomalies,
        "explanation_status": status,
        "evidence": evidence if status == "fidèle" else [],
        "priority_review": bool(reasons),
        "review_reasons": reasons,
    }


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    explanations = {e["timestamp"]: e for e in read(EXPLANATIONS)}
    counts = {w.metric.timestamp: len(w.anomalies) for w in load_windows()}
    alerts = [build_alert(p, explanations[p["timestamp"]], counts[p["timestamp"]])
              for p in read(PLANS)]

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for a in alerts:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    for a in alerts:
        print(f"\n[{a['timestamp']}] criticité {a['criticality'].upper()} | "
              f"+{a['servers_to_add']} serveur(s) | {a['runbook']}")
        print(f"    anomalies : {a['anomalies_in_window']}/3 | explication {a['explanation_status']}")
        for part in a["evidence"]:
            print(f"    indice : {part[:80]}")
        if a["priority_review"]:
            print(f"    à vérifier : {', '.join(a['review_reasons'])}")
    print(f"\n{len(alerts)} alertes écrites dans {OUTPUT}")


if __name__ == "__main__":
    main()
