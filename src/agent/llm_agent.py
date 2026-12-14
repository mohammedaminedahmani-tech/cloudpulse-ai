"""Agent DevOps avec LLM : il cherche dans la base, puis rédige un plan (sans rien exécuter)."""
import json
import re
from pathlib import Path

from src.agent.rag import Retriever, load_runbooks

ALERTS = Path("data/stream/alerts.jsonl")
OUTPUT = Path("data/stream/llm_plans.jsonl")
KNOWLEDGE = Path("docs/pole3/knowledge.md")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

SEARCH_PROMPT = """Tu es un agent DevOps. Tu disposes d'un outil de recherche dans une base de fiches.
Réponds uniquement par une ligne de mots-clés tirés du log, pour trouver la bonne fiche."""

PLAN_PROMPT = """Tu es un agent DevOps. Rédige un plan d'action numéroté, en français,
à partir de la fiche fournie uniquement. N'invente aucune commande."""


def words(text):
    return {w[:4] for w in re.findall(r"\w+", text.lower()) if len(w) > 3}


def parse_steps(answer):
    """Étapes numérotées, sans le gras Markdown ; les étapes vides sont ignorées."""
    found = re.findall(r"^\s*\d+[.)][ \t]*(.*)$", answer.replace("**", ""), re.M)
    return [step.strip() for step in found if step.strip()]


def grounded(step, sources, threshold=0.6):
    """Une étape est fondée si la plupart de ses mots figurent dans une fiche consultée."""
    used = words(step)
    return bool(used) and any(len(used & words(s["text"])) / len(used) >= threshold for s in sources)


def run_agent(alert, retriever, generate):
    """Le LLM choisit la requête, l'outil cherche, puis le LLM rédige le plan."""
    log = alert["log"][:600]
    answer = generate([{"role": "system", "content": SEARCH_PROMPT},
                       {"role": "user", "content": f"Log anormal : {log}"}]).strip()
    query = answer.split("\n")[0].replace("CHERCHER:", "").strip()

    doc, _ = retriever.search(f"{alert['log']} {query}")

    steps, text = [], ""
    if doc is not None:
        task = (f"Alerte {alert['criticality']}.\nLog anormal : {log}\n\n"
                f"Fiche :\n{doc['text']}")
        # Le début de la réponse est imposé pour obtenir une liste numérotée.
        text = "1." + generate([{"role": "system", "content": PLAN_PROMPT},
                                {"role": "user", "content": task}], prefix="1.")
        steps = parse_steps(text)

    consulted = [doc] if doc else []
    fallback = not steps
    plan = steps or (parse_steps(doc["text"]) if doc else alert["incident_plan"])
    return {
        "timestamp": alert["timestamp"],
        "criticality": alert["criticality"],
        "query": query,
        "consulted": [d["title"] for d in consulted],
        "plan": plan,
        "fallback": fallback,
        "ungrounded_steps": [s for s in steps if not grounded(s, consulted)],
        "human_validation": True,
        "trace": [answer, text],
    }


def load_llm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).to(device).eval()

    def generate(messages, prefix=""):
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = tok(prompt + prefix, return_tensors="pt", add_special_tokens=False).to(device)
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    return generate


def main():
    with open(ALERTS, encoding="utf-8") as f:
        alerts = [json.loads(line) for line in f if line.strip()]
    docs = [d for d in load_runbooks(KNOWLEDGE) if "Famille : capacite" not in d["text"]]
    retriever, generate = Retriever(docs), load_llm()
    results = [run_agent(a, retriever, generate) for a in alerts]

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for r in results:
        print(f"\n[{r['timestamp']}] {r['criticality']} | fiche : {', '.join(r['consulted'])}")
        print(f"    requête du LLM : {r['query'][:90]}")
        for i, step in enumerate(r["plan"], 1):
            mark = "  (NON FONDÉE)" if step in r["ungrounded_steps"] else ""
            print(f"    {i}. {step}{mark}")
        if r["fallback"]:
            print("    (le LLM n'a pas produit de plan : plan de la fiche repris)")
    total = sum(len(r["plan"]) for r in results if not r["fallback"])
    bad = sum(len(r["ungrounded_steps"]) for r in results)
    print(f"\nPlans de repli : {sum(r['fallback'] for r in results)}/{len(results)}")
    print(f"Étapes non fondées : {bad}/{total}")


if __name__ == "__main__":
    main()
