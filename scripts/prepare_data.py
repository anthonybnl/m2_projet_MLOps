"""prepare_data.py - Préparation du jeu de données Wine Quality (vins rouges et blancs)."""
import argparse

import pandas as pd

TARGET = "bon_vin"      # cible créée à partir de la note "quality"
COLOR = "is_red"        # couleur du vin : 1 = rouge, 0 = blanc


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--red", default="data/winequality-red.csv")
    parser.add_argument("--white", default="data/winequality-white.csv")
    parser.add_argument("--out", default="data/wine_clean.csv")
    return parser.parse_args()


def main():
    args = parse_args()

    # Lecture des deux fichiers (séparateur point-virgule)
    red = pd.read_csv(args.red, sep=";")
    white = pd.read_csv(args.white, sep=";")
    assert list(red.columns) == list(white.columns), "Les deux fichiers n'ont pas les mêmes colonnes"

    # La couleur est codée en 0/1 car train.py n'accepte que des variables numériques
    red[COLOR] = 1
    white[COLOR] = 0

    # Fusion : ignore_index=True redonne un numéro unique à chaque ligne
    df = pd.concat([red, white], ignore_index=True)

    df[TARGET] = (df["quality"] >= 7).astype(int)       # 1 = bon vin
    df = df.drop(columns=["quality"])                   # la note n'est pas une variable

    # Contrôles de qualité : le script s'arrête ici si les données ne sont pas conformes
    assert TARGET in df.columns, f"Colonne cible '{TARGET}' introuvable"
    assert df.isna().sum().sum() == 0, "Valeurs manquantes détectées"
    assert set(df[TARGET].unique()) <= {0, 1}, "La cible doit valoir 0 ou 1"
    assert set(df[COLOR].unique()) == {0, 1}, "Il manque des vins rouges ou blancs"

    # L'index est écrit en première colonne : train.py le relit avec index_col=0
    df.to_csv(args.out)
    print(f"{df.shape[0]} lignes ({len(red)} rouges, {len(white)} blancs), "
          f"{df.shape[1]} colonnes, taux de bons vins = {df[TARGET].mean():.1%} -> {args.out}")


if __name__ == "__main__":
    main()
