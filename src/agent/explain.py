"""XAI par occlusion : quels morceaux d'un log le font classer « anomalie » ?"""
import json
import random
from pathlib import Path

PLANS = Path("data/stream/remediations.jsonl")
OUTPUT = Path("data/stream/explanations.jsonl")


def split_log(text):
    """Découpe en événements (HDFS, séparés par « | ») ou en mots (BGL)."""
    sep = " | " if " | " in text else " "
    return [part for part in text.split(sep) if part], sep


def without(parts, sep, removed):
    """Le log privé des morceaux dont les positions sont dans `removed`."""
    return sep.join(p for i, p in enumerate(parts) if i not in removed)


def explain(text, score, top_k=3, draws=10, seed=0):
    """`score(liste_de_textes)` retourne les probabilités d'anomalie.

    Importance d'un morceau = baisse de la probabilité quand on le retire.
    Fidélité : retirer les morceaux les plus importants doit faire baisser
    la probabilité davantage que retirer des morceaux au hasard.
    """
    parts, sep = split_log(text)
    variants = [without(parts, sep, {i}) for i in range(len(parts))]
    base, *probs = score([text] + variants)
    ranked = sorted(((float(base - p), i) for i, p in enumerate(probs)), reverse=True)

    k = min(top_k, len(parts) - 1)
    top = {i for _, i in ranked[:k]}
    rng = random.Random(seed)
    others = [set(rng.sample(range(len(parts)), k)) for _ in range(draws)]
    p_top, *p_random = score([without(parts, sep, top)] + [without(parts, sep, r) for r in others])

    return {
        "probability": round(float(base), 4),
        "important": [{"part": parts[i], "drop": round(d, 4)} for d, i in ranked[:top_k]],
        "drop_top": round(float(base - p_top), 4),
        "drop_random": round(float(base - sum(p_random) / len(p_random)), 4),
    }


def model_scorer():
    """Charge le modèle LoRA+EWC du pôle 2 (avec sa température)."""
    import torch
    from src.logs.calibration import softmax
    from src.logs.stream_logs import get_logits, load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, cfg = load_model(device)

    def score(texts):
        logits = get_logits(model, tok, texts, device, cfg["max_len"])
        return softmax(logits, cfg["temperature"])[:, 1]

    return score


def main():
    with open(PLANS, encoding="utf-8") as f:
        plans = [json.loads(line) for line in f if line.strip()]
    score = model_scorer()

    with open(OUTPUT, "w", encoding="utf-8") as out:
        for plan in plans:
            result = {"timestamp": plan["timestamp"], **explain(plan["log"], score)}
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"\n[{result['timestamp']}] P(anomalie) = {result['probability']:.3f}")
            for item in result["important"]:
                print(f"    {item['drop']:+.3f}  {item['part'][:90]}")
            print(f"    baisse sans les 3 principaux : {result['drop_top']:+.3f} "
                  f"| sans 3 au hasard : {result['drop_random']:+.3f}")
    print(f"\n{len(plans)} explications écrites dans {OUTPUT}")


if __name__ == "__main__":
    main()
