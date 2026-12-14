# Évaluation du pôle 3

## Classifieur de logs (flux)

- Logs : 906
- Exactitude : 0.974
- ECE (10 tranches) : 0.030

## Sensibilité du seuil de confiance (actuel : 0.80)

| Seuil | Logs douteux | Erreur si douteux | Erreur si sûr | Erreurs repérées | Déclenchements |
|---|---|---|---|---|---|
| 0.60 | 23 | 21.7% | 2.2% | 5/24 | 8 |
| 0.70 | 48 | 18.8% | 1.7% | 9/24 | 8 |
| 0.80 | 76 | 15.8% | 1.4% | 12/24 | 8 |
| 0.90 | 152 | 8.6% | 1.5% | 13/24 | 6 |
| 0.95 | 222 | 7.2% | 1.2% | 16/24 | 5 |

## Hésitation du DQN et saturation

| Agent | Fenêtres | Saturées | Taux de saturation |
|---|---|---|---|
| Hésitant | 76 | 1 | 1.3% |
| Sûr | 226 | 7 | 3.1% |

Les logs sont associés aux fenêtres par simulation : ces chiffres ne montrent pas de lien réel entre charge et logs.
