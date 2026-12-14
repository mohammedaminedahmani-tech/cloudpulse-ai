"""Jointure des flux du pôle 1 (métriques) et du pôle 2 (incidents) sur le timestamp."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.common.schemas import MetricEvent
from src.logs.incident import IncidentEvent

STREAM = Path("data/stream")


@dataclass
class Window:
    """Une fenêtre de 5 minutes : ses métriques et les logs classés."""
    metric: MetricEvent
    incidents: list

    @property
    def anomalies(self):
        return [i for i in self.incidents if i.label == "anomalie"]


def read_jsonl(path, cls):
    with open(path, encoding="utf-8") as f:
        return [cls.from_json(line) for line in f if line.strip()]


def load_windows(folder=STREAM):
    metrics = read_jsonl(Path(folder) / "metrics.jsonl", MetricEvent)
    by_ts = defaultdict(list)
    for incident in read_jsonl(Path(folder) / "incidents.jsonl", IncidentEvent):
        by_ts[incident.timestamp].append(incident)
    return [Window(m, by_ts.get(m.timestamp, [])) for m in metrics]


if __name__ == "__main__":
    windows = load_windows()
    print("Fenêtres             :", len(windows))
    print("Logs joints          :", sum(len(w.incidents) for w in windows))
    print("Fenêtres sans log    :", sum(not w.incidents for w in windows))
    print("Fenêtres saturées    :", sum(w.metric.saturated for w in windows))
    print("Saturées + anomalie  :", sum(w.metric.saturated and bool(w.anomalies) for w in windows))
