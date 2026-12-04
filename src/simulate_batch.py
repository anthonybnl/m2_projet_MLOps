"""Fabrique un nouveau lot de vins pour la démonstration du monitoring.

  --mode normal : 70 % des vins tirés au hasard (pas de dérive)
  --mode crise  : même tirage, puis une mauvaise année simulée : moins d'alcool,
                  plus d'acidité volatile et une partie des bons vins déclassés

Les deux fichiers produits (rouge et blanc) ont le même format que les originaux,
ils passent donc par prepare_data.py comme de vraies données.
"""
import argparse

import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--red", default="data/winequality-red.csv")
    parser.add_argument("--white", default="data/winequality-white.csv")
    parser.add_argument("--mode", default="normal", choices=["normal", "crise"])
    return parser.parse_args()


def mauvaise_annee(lot, rng):
    lot["alcohol"] = (lot["alcohol"] - 1).round(1)
    lot["volatile acidity"] = (lot["volatile acidity"] * 1.3).round(3)
    declasses = (lot["quality"] >= 7) & (rng.random(len(lot)) < 0.5)
    lot.loc[declasses, "quality"] = 6
    return lot


def main():
    args = parse_args()
    rng = np.random.default_rng(7)

    for couleur, chemin in [("red", args.red), ("white", args.white)]:
        lot = pd.read_csv(chemin, sep=";").sample(frac=0.7, random_state=7)
        if args.mode == "crise":
            lot = mauvaise_annee(lot, rng)

        out = f"data/lot_{args.mode}_{couleur}.csv"
        lot.to_csv(out, sep=";", index=False)
        print(f"{len(lot)} vins, taux de bons vins = {(lot['quality'] >= 7).mean():.1%} -> {out}")

# python src/simulate_batch.py --mode crise
# python src/simulate_batch.py --mode normal

if __name__ == "__main__":
    main()
