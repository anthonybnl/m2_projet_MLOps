# Commandes du projet

Toutes les commandes se lancent depuis la racine du projet (et non depuis `src/`), car les chemins `data/...` en dépendent.

## Installation
```powershell
uv sync
.venv\Scripts\activate
```

Créer un fichier `.env` à la racine (à ne jamais commiter) :

```
MLFLOW_TRACKING_URI=https://dagshub.com/<utilisateur>/<depot>.mlflow
MLFLOW_TRACKING_USERNAME=<utilisateur>
MLFLOW_TRACKING_PASSWORD=<token DagsHub>
```

## Enchaînement habituel

```powershell
python src/prepare_data.py
python src/train.py --model rf
python src/register_if_better.py
```

## prepare_data.py

Fusionne les vins rouges et blancs et crée la cible `bon_vin` (note de 7 ou plus).

```powershell
python src/prepare_data.py
python src/prepare_data.py --red data/winequality-red.csv --white data/winequality-white.csv --out data/wine_clean.csv
```

| Option | Défaut |
|---|---|
| `--red` | `data/winequality-red.csv` |
| `--white` | `data/winequality-white.csv` |
| `--out` | `data/wine_clean.csv` |

## train.py

Entraîne un modèle, choisit le seuil de décision et envoie le tout dans l'expérience MLflow `wine`.

```powershell
python src/train.py --model logreg
python src/train.py --model rf
python src/train.py --model hgbc
python src/train.py --model rf --class_weight none
python src/train.py --model rf --n_estimators 200 --max_depth 8
python src/train.py --model rf --beta 0.3
```

| Option | Défaut | Rôle |
|---|---|---|
| `--data` | `data/wine_clean.csv` | données préparées |
| `--model` | `logreg` | `logreg`, `rf` ou `hgbc` |
| `--class_weight` | `balanced` | `none` ou `balanced` |
| `--test_size` | `0.3` | part des données gardée pour le test |
| `--n_estimators` | `100` | nombre d'arbres ou d'itérations (`rf`, `hgbc`) |
| `--max_depth` | aucune limite | profondeur des arbres (`rf`, `hgbc`) |
| `--beta` | `0.5` | choix du seuil : sous 1 on favorise la précision, 1 donne le F1 |

## register_if_better.py

Compare le dernier run réussi au champion sur la métrique `f05`. S'il fait strictement mieux, il devient la nouvelle version de `wine-model` avec l'alias `champion`.

À lancer juste après `train.py`.

```powershell
python src/register_if_better.py
```

| Option | Défaut | Rôle |
|---|---|---|
| `--data` | `data/wine_clean.csv` | données utilisées par le dernier entraînement |
| `--ref` | `data/reference.csv` | copie des données, référence pour la dérive |

Attention : la référence est remplacée à chaque lancement, même si le champion ne change pas.

## check_drift.py

Compare un lot de données à la référence. Chaque contrôle crée un run dans l'expérience `wine-monitoring`.

```powershell
python src/check_drift.py
python src/check_drift.py --new data/lot_crise.csv
python src/check_drift.py --new data/lot_crise.csv --threshold 0.5
```

| Option | Défaut |
|---|---|
| `--new` | `data/wine_clean.csv` |
| `--ref` | `data/reference.csv` |
| `--threshold` | `0.2` |

## simulate_batch.py

Fabrique un nouveau lot pour la démonstration : `normal` (pas de dérive) ou `crise` (dérive). Il produit `data/lot_<mode>_red.csv` et `data/lot_<mode>_white.csv`.

```powershell
python src/simulate_batch.py --mode normal
python src/simulate_batch.py --mode crise
```

| Option | Défaut |
|---|---|
| `--red` | `data/winequality-red.csv` |
| `--white` | `data/winequality-white.csv` |
| `--mode` | `normal` |

## Démonstration du monitoring

Il faut d'abord une référence, créée par `register_if_better.py` sur les données d'origine.

Lot sans dérive :

```powershell
python src/simulate_batch.py --mode normal
python src/prepare_data.py --red data/lot_normal_red.csv --white data/lot_normal_white.csv --out data/lot_normal.csv
python src/check_drift.py --new data/lot_normal.csv
```

Lot avec dérive :

```powershell
python src/simulate_batch.py --mode crise
python src/prepare_data.py --red data/lot_crise_red.csv --white data/lot_crise_white.csv --out data/lot_crise.csv
python src/check_drift.py --new data/lot_crise.csv
```

Si la dérive est détectée, on réentraîne sur ce lot :

```powershell
python src/train.py --data data/lot_crise.csv --model rf
python src/register_if_better.py --data data/lot_crise.csv
```
