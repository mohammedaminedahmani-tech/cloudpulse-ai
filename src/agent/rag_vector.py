"""RAG vectoriel (embeddings + FAISS) et comparaison avec TF-IDF."""
import csv
from pathlib import Path

import faiss
import numpy as np

from src.agent.rag import Retriever, load_runbooks

KNOWLEDGE = Path("docs/pole3/knowledge.md")
REPORT = Path("docs/pole3/rag.md")
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EXPECTED = {"A": {"hdfs"}, "B": {"materiel", "reseau", "stockage"}}


def default_encoder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL)
    return lambda texts: model.encode(list(texts), normalize_embeddings=True)


def family(doc):
    """Famille déclarée dans la fiche (ligne « Famille : ... »)."""
    for line in doc["text"].splitlines():
        if line.startswith("Famille :"):
            return line.split(":", 1)[1].strip()
    return None


class VectorRetriever:
    """Base vectorielle des fiches d'incident (similarité cosinus)."""

    def __init__(self, docs, encode=None):
        self.docs = [d for d in docs if family(d) != "capacite"]
        self.encode = encode or default_encoder()
        vectors = np.asarray(self.encode([d["text"] for d in self.docs]), dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query):
        vector = np.asarray(self.encode([query]), dtype="float32")
        scores, ids = self.index.search(vector, 1)
        return self.docs[ids[0][0]], float(scores[0][0])


def anomaly_logs(task):
    with open(f"data/logs/task_{task}_test.csv", encoding="utf-8", newline="") as f:
        return sorted({row["text"] for row in csv.DictReader(f) if row["label"] == "1"})


def accuracy(retriever, task):
    """Part des logs pour lesquels la fiche appartient à la bonne famille."""
    logs = anomaly_logs(task)
    hits = 0
    for log in logs:
        doc, _ = retriever.search(log)
        hits += doc is not None and family(doc) in EXPECTED[task]
    return hits / len(logs), len(logs)


def main():
    docs = load_runbooks(KNOWLEDGE)
    retrievers = {
        "TF-IDF": Retriever([d for d in docs if family(d) != "capacite"]),
        "Embeddings + FAISS": VectorRetriever(docs),
    }
    lines = [
        "# Comparaison des recherches",
        "",
        "| Méthode | HDFS | BGL |",
        "|---|---|---|",
    ]
    for name, retriever in retrievers.items():
        (a, na), (b, nb) = accuracy(retriever, "A"), accuracy(retriever, "B")
        lines.append(f"| {name} | {a:.1%} ({na} logs) | {b:.1%} ({nb} logs) |")
    lines += [
        "",
        "Mesure : la fiche retrouvée appartient à la bonne famille (HDFS, ou matériel, "
        "réseau et stockage pour BGL). Elle ne dit pas si la fiche précise est la bonne.",
    ]
    report = "\n".join(lines) + "\n"
    REPORT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
