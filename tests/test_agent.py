"""Tests du pôle 3."""
from src.agent.explain import explain
from src.agent.llm_agent import run_agent
from src.agent.loader import load_windows
from src.agent.rag import Retriever, load_runbooks
from src.agent.uncertainty import assess, q_margin


def test_q_margin_ecart_entre_les_deux_meilleures():
    assert q_margin([1.0, 5.0, 3.0]) == 2.0


def test_jointure_trois_logs_par_fenetre():
    windows = load_windows()
    assert windows and all(len(w.incidents) == 3 for w in windows)


def test_agent_declenche_seulement_si_sature():
    for window in load_windows():
        if assess(window, 0.0)["trigger_agent"]:
            assert window.metric.saturated and window.anomalies


def test_rag_retrouve_la_fiche_hdfs():
    doc, score = Retriever(load_runbooks()).search("hdfs block datanode")
    assert doc["title"] == "Erreur de bloc HDFS" and score > 0


def test_rag_sans_mot_connu():
    assert Retriever(load_runbooks()).search("zzz") == (None, 0.0)


def test_explication_trouve_le_mot_decisif():
    def score(texts):
        return [0.9 if "FATAL" in t else 0.1 for t in texts]

    result = explain("RAS KERNEL FATAL power off", score)
    assert result["important"][0]["part"] == "FATAL"


def test_agent_llm_cherche_puis_signale_une_etape_inventee():
    answers = iter(["CHERCHER: hdfs block datanode",
                    "PLAN:\n1. Identifier le bloc et le DataNode concernés.\n2. Formater immédiatement tous les volumes."])
    alert = {"timestamp": 1, "criticality": "élevée", "servers_to_add": 1,
             "log": "hdfs block", "incident_plan": []}
    result = run_agent(alert, Retriever(load_runbooks()), lambda _: next(answers))
    assert result["consulted"] == ["Erreur de bloc HDFS"]
    assert result["ungrounded_steps"] == ["Formater immédiatement tous les volumes."]


def test_agent_llm_repli_si_reponse_inutilisable():
    alert = {"timestamp": 1, "criticality": "élevée", "servers_to_add": 1,
             "log": "hdfs block", "incident_plan": ["étape de secours"]}
    result = run_agent(alert, Retriever(load_runbooks()), lambda _: "je ne sais pas")
    assert result["fallback"] and result["plan"] == ["étape de secours"]
