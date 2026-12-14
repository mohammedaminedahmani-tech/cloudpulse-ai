"""Agent DevOps avec LLM : il cherche dans la base, puis rédige un plan (sans rien exécuter)."""
import json
import re
from pathlib import Path

from src.agent.rag import Retriever, load_runbooks

ALERTS = Path("data/stream/alerts.jsonl")
OUTPUT = Path("data/stream/llm_plans.jsonl")
KNOWLEDGE = Path("docs/pole3/knowledge.md")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM = """Tu es un agent DevOps. Tu disposes d'un seul outil : la recherche dans la base de fiches.
À chaque tour, réponds avec UNE des deux formes :
CHERCHER: <mots-clés, de préférence ceux du log>
PLAN:
1. <étape>
2. <étape>
Cherche avant de proposer un plan. Le plan reprend uniquement les étapes des fiches consultées."""


def words(text):
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 3}


def parse_steps(answer):
    if "PLAN:" not in answer:
        return []
    body = answer.split("PLAN:", 1)[1]
    return [m.group(1).strip() for m in re.finditer(r"^\s*\d+[.)]\s*(.+)$", body, re.M)]


def grounded(step, sources, threshold=0.6):
    """Une étape est fondée si la plupart de ses mots figurent dans une fiche consultée."""
    used = words(step)
    return bool(used) and any(len(used & words(s["text"])) / len(used) >= threshold for s in sources)


def run_agent(alert, retriever, generate, max_turns=3):
    """Boucle agent : le LLM choisit de chercher ou de conclure."""
    task = (f"Alerte {alert['criticality']} : il manque {alert['servers_to_add']} serveur(s).\n"
            f"Log anormal : {alert['log'][:600]}")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    consulted, trace, steps = [], [], []

    for _ in range(max_turns):
        answer = generate(messages).strip()
        trace.append(answer)
        messages.append({"role": "assistant", "content": answer})
        steps = parse_steps(answer)
        if steps and consulted:
            break
        query = answer.split("CHERCHER:", 1)[1].split("\n")[0] if "CHERCHER:" in answer else ""
        doc, _ = retriever.search(query.strip() or alert["log"])
        if doc is None:
            doc, _ = retriever.search(alert["log"])
        if doc is None:
            break
        consulted.append(doc)
        steps = []
        messages.append({"role": "user", "content": f"Fiche trouvée :\n{doc['text']}\nRéponds maintenant."})

    checks = [grounded(s, consulted) for s in steps]
    fallback = not steps
    return {
        "timestamp": alert["timestamp"],
        "criticality": alert["criticality"],
        "consulted": [d["title"] for d in consulted],
        "plan": steps or alert["incident_plan"],
        "fallback": fallback,
        "ungrounded_steps": [s for s, ok in zip(steps, checks) if not ok],
        "human_validation": True,
        "trace": trace,
    }


def load_llm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).to(device).eval()

    def generate(messages):
        inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True).to(device)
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
        print(f"\n[{r['timestamp']}] {r['criticality']} | fiches : {', '.join(r['consulted'])}")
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
