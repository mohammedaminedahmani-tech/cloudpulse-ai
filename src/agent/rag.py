"""Recherche (TF-IDF) de la fiche de remédiation la plus proche d'un log."""
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.agent.loader import load_windows

RUNBOOKS = Path("docs/pole3/runbooks.md")


def load_runbooks(path=RUNBOOKS):
    """Découpe le fichier en fiches : une par titre de niveau 2."""
    parts = Path(path).read_text(encoding="utf-8").split("\n## ")[1:]
    return [{"title": p.split("\n", 1)[0].strip(), "text": p.strip()} for p in parts]


class Retriever:
    def __init__(self, docs):
        self.docs = docs
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform([d["text"] for d in docs])

    def search(self, query):
        """Retourne (fiche, score), ou (None, 0.0) si aucun mot ne correspond."""
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        best = scores.argmax()
        if scores[best] == 0:
            return None, 0.0
        return self.docs[best], float(scores[best])


if __name__ == "__main__":
    retriever = Retriever(load_runbooks())
    for w in load_windows():
        if not (w.metric.saturated and w.anomalies):
            continue
        log = max(w.anomalies, key=lambda i: i.confidence)
        doc, score = retriever.search(log.log_text)
        title = doc["title"] if doc else "aucune fiche trouvée"
        print(f"\n[{w.metric.timestamp}] {log.log_text[:150]}")
        print(f"  -> {title} (score {score:.2f})")
