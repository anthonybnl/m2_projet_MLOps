# Groupe Dream Team - Wine Quality

## Membres et rôles

- Ben Ayed Neïl
- Haci Yilmazer
- Steven Carlot
- Anthony Blondel
- Ilies Idir

## Liens

- Vidéo : à compléter
- Code (GitHub) : https://github.com/anthonybnl/m2_projet_MLOps
- Interface MLflow (DagsHub) : https://dagshub.com/sqsdfghgg/m2-projet-MLOps.mlflow

## Données

- Dataset : [Wine Quality (UCI)](https://archive.ics.uci.edu/dataset/186/wine+quality), vins rouges et blancs réunis
- Nombre de lignes : 6497 (1599 rouges, 4898 blancs)
- Cible : `bon_vin`
- Cas positif : vin avec une note de qualité >= 7
- Proportion de cas positifs : 19,7 %

La couleur est ajoutée avec les colonnes `is_red` et `is_white`, et la note `quality` est retirée des variables. Détail de l'analyse : [doc/EDA.md](doc/EDA.md).

## Pipeline

DAG Airflow [dags/pipeline.py](dags/pipeline.py), planifié chaque mois :

1. `preprocessing` : fusion des deux fichiers et contrôles de qualité
2. `check_drift` : si aucune dérive, la suite est ignorée
3. `train` : random forest, suivi dans l'expérience MLflow `wine`
4. `register_if_better` : le modèle `wine-model` ne reçoit une nouvelle version avec l'alias `champion` que s'il fait strictement mieux

## Métrique

La métrique principale retenue est la **précision (precision)**.

Notre objectif est que lorsqu'un vin est prédit comme étant un bon vin, cette prédiction soit la plus fiable possible. Nous cherchons donc à limiter les faux positifs.

Maximiser la précision seule donnerait un modèle qui ne repère presque aucun bon vin. Pour choisir le seuil de décision et départager champion et challenger, nous utilisons donc le **F0.5**, qui favorise la précision sans ignorer le rappel.

L'accuracy n'est pas retenue : répondre toujours "pas bon" donne déjà 0,803.

## Résultats

Jeu de test de 30 % (découpage stratifié), `class_weight=balanced`, `beta=0.5`. Le seuil est choisi en validation croisée sur le jeu d'entraînement.

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Modèle | régression logistique | random forest | gradient boosting |
| Seuil retenu | 0,756 | 0,737 | 0,797 |
| Accuracy | 0,810 | **0,882** | 0,867 |
| Precision | 0,525 | **0,909** | 0,762 |
| Recall | 0,363 | 0,444 | **0,467** |
| F1-score | 0,429 | **0,596** | 0,579 |
| F0.5 | 0,482 | **0,752** | 0,676 |
| AUC | 0,815 | **0,911** | 0,896 |

Effet de `beta` sur la random forest : avec `beta=1`, le rappel monte à 0,757 mais la précision tombe à 0,620.

## Réglage retenu

- Modèle : random forest (`rf`)
- Paramètres : `class_weight=balanced`, `n_estimators=100`, `max_depth` illimitée, `beta=0.5`

Ce réglage obtient la meilleure précision (environ 9 prédictions "bon vin" sur 10 sont justes) et le meilleur F0.5. En contrepartie, il ne repère que 44 % des bons vins.

## Bonus réalisés

### Monitoring de la dérive

`check_drift.py` mesure, pour chaque variable, l'écart de moyenne avec les données du dernier entraînement, en nombre d'écarts-types. Au-delà de 0,2, on réentraîne. Les contrôles sont suivis dans l'expérience `wine-monitoring`.

`simulate_batch.py` fabrique les lots de démonstration. Le lot "crise" retire 1 degré d'alcool, augmente l'acidité volatile de 30 % et déclasse une partie des bons vins.

| Lot | drift_score | Décision |
|---|---|---|
| Données identiques à la référence | 0,000 | pas de réentraînement |
| Lot normal | 0,020 | pas de réentraînement |
| Lot crise | 0,818 | réentraînement |

### Application Streamlit

`src/app.py` charge le champion depuis le Registry, affiche sa version et ses métriques, et prédit sur un vin composé à la main ou tiré du jeu de test.

## Lancer le projet

Créer un fichier `.env` avec `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` et `MLFLOW_TRACKING_PASSWORD`, puis :

```powershell
docker compose up -d --build
```

Les commandes de chaque script sont décrites dans [src/commande.md](src/commande.md).

## Difficultés rencontrées et solutions

### Configuration du pipeline

Configuration et intégration des différents composants (Docker, Airflow et MLflow). Nous avons utilisé les logs Airflow et exécuté les scripts directement dans les conteneurs pour identifier et corriger les erreurs.

### Classes déséquilibrées

Avec le seuil par défaut, le premier modèle ne retrouvait qu'un bon vin sur quatre. Nous avons pondéré les classes et choisi le seuil de décision en validation croisée.

### Sauvegarde du gradient boosting

MLflow refusait d'enregistrer le modèle à cause d'un type scikit-learn non reconnu. Il a fallu le déclarer dans `skops_trusted_types`.
