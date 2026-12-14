"""Agent DevOps : détecte, consulte les fiches et propose un plan (sans rien exécuter)."""
import json
import math
from pathlib import Path

from src.agent.loader import load_windows
from src.agent.rag import Retriever, load_runbooks
from src.agent.uncertainty import LOG_THRESHOLD, assess, dqn_threshold

OUTPUT = Path("data/stream/remediations.jsonl")


def actions_of(doc):
    """Extrait les étapes numérotées d'une fiche."""
    return [line.split(". ", 1)[1] for line in doc["text"].splitlines() if line[:1].isdigit()]


def propose(window, retriever, docs, margin_threshold):
    """Retourne un plan si la fenêtre déclenche l'agent, sinon None."""
    state = assess(window, margin_threshold)
    if not state["trigger_agent"]:
        return None

    log = max(window.anomalies, key=lambda i: i.confidence)
    doc, score = retriever.search(log.log_text)
    capacity = next(d for d in docs if d["title"] == "Saturation de capacité")

    reasons = []
    if state["dqn_hesitant"]:
        reasons.append("l'agent d'autoscaling hésite")
    if any(i.confidence < LOG_THRESHOLD for i in window.incidents):
        reasons.append("au moins un log est classé avec une faible confiance")
    if doc is None:
        reasons.append("aucune fiche ne correspond au log")

    return {
        "timestamp": window.metric.timestamp,
        "log": log.log_text,
        "log_confidence": log.confidence,
        "servers_to_add": math.ceil(window.metric.missing_servers),
        "capacity_plan": actions_of(capacity),
        "runbook": doc["title"] if doc else None,
        "retrieval_score": round(score, 3),
        "incident_plan": actions_of(doc) if doc else [],
        "priority_review": bool(reasons),
        "review_reasons": reasons,
    }


if __name__ == "__main__":
    windows = load_windows()
    docs = load_runbooks()
    retriever = Retriever(docs)
    threshold = dqn_threshold(windows)
    plans = [p for w in windows if (p := propose(w, retriever, docs, threshold))]

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for plan in plans:
            f.write(json.dumps(plan, ensure_ascii=False) + "\n")

    for p in plans:
        flag = "À VÉRIFIER EN PRIORITÉ" if p["priority_review"] else "standard"
        print(f"[{p['timestamp']}] +{p['servers_to_add']} serveur(s) | {p['runbook']} | {flag}")
        for reason in p["review_reasons"]:
            print(f"    - {reason}")
    print(f"\n{len(plans)} plans écrits dans {OUTPUT}")
