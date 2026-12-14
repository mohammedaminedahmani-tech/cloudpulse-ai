# Pôle 3 : confiance, XAI et agent DevOps (T9, T3)

**Auteur : Ismail Mouass (étudiant 3).**

Ce pôle lit les flux des pôles 1 et 2, mesure l'incertitude, propose un plan de remédiation
pour les fenêtres saturées et explique le classement des logs. **L'agent n'exécute rien** :
un humain valide chaque plan.

## Fichiers

| Fichier | Rôle |
|---|---|
| `loader.py` | Jointure de `metrics.jsonl` et `incidents.jsonl` sur `timestamp` |
| `uncertainty.py` | Écart entre les 2 meilleures valeurs Q, confiance du classifieur |
| `rag.py` | Recherche TF-IDF dans `docs/pole3/runbooks.md` |
| `agent.py` | Plans de remédiation (`data/stream/remediations.jsonl`) |
| `explain.py` | Explication par occlusion (`data/stream/explanations.jsonl`), GPU conseillé |
| `evaluate.py` | ECE, seuils, hésitation du DQN (`docs/pole3/evaluation.md`) |

## Reproduire

Depuis la racine du projet :

```bash
python -m src.agent.loader
python -m src.agent.uncertainty
python -m src.agent.agent
python -m src.agent.evaluate
python -m pytest tests -q
```

L'explication charge le modèle du pôle 2 (environ 1 Go à télécharger). Sur Google Colab (GPU T4) :

```python
!pip install -q transformers peft
!pip install -q -U torchao
!python -m src.agent.explain
```

## Fonctionnement de l'agent

1. Déclenchement : fenêtre saturée et au moins un log « anomalie » avec une confiance d'au moins 0,80.
2. Capacité : ajouter le nombre de serveurs manquants, arrondi au supérieur.
3. Incident : retrouver la fiche la plus proche du log.
4. Priorité de vérification : DQN hésitant, log douteux ou aucune fiche trouvée.

L'agent suit des règles fixes, sans LLM.

## Résultats

- 302 fenêtres, 906 logs, 8 fenêtres saturées, 8 plans.
- Classifieur sur le flux : exactitude 0,974, ECE 0,030.
- Seuil 0,80 : 15,8 % d'erreur parmi les logs douteux contre 1,4 % parmi les autres ; 12 erreurs sur 24 repérées.
- Au-delà de 0,80, des saturations ne déclenchent plus l'agent (6 sur 8 à 0,90).
- Hésitation du DQN : 1,3 % de saturation quand il hésite, 3,1 % sinon. Trop peu de saturations pour conclure.
- XAI : explication fidèle sur 4 des 5 logs HDFS et sur aucun des 3 logs BGL (le retrait des 3 morceaux
  les plus importants est comparé à un retrait au hasard).

## Limites

- Le lien charge ↔ logs est **simulé** (pôle 2) : aucune corrélation réelle n'est démontrée.
- Fiches de remédiation génériques, à valider avec la documentation officielle.
- TF-IDF compare des mots, pas du sens. Le cas `socket closed` (timestamp 322800) pourrait relever
  de la fiche réseau et non de la fiche matérielle.
- La pertinence des fiches a été vérifiée à l'œil sur 8 cas seulement.
- Seuils choisis à la main et comparés sur les données d'évaluation.

## Perspectives

- Remplacer TF-IDF par des embeddings et enrichir les fiches.
- Faire rédiger les plans par un LLM à partir des fiches retrouvées.
- Tester d'autres méthodes d'explication sur les messages BGL courts.
