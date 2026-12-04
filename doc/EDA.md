# Analyse exploratoire des données

## La cible : bon_vin

La cible est une variable binaire, 0 ou 1.

Elle est calculée à partir de la colonne `quality` : elle prend la valeur `1` si la qualité du vin est supérieure ou égale à 7, et `0` sinon.

![](./eda/eda_stats_bon_vin.png)

**Nous avons 6497 lignes dans notre dataset.**.

Voici la distribution des différentes valeurs de la cible :

![](./eda/eda_bon_vin.png)

**Nous avons 19.7% de bons vins dans notre dataset**. Les classes sont donc légèrement déséquilibrées.

## Les couleurs des vins : color

La couleur des vins est une variable catégorielle :

![](./eda/eda_couleurs.png)

Cette variable a été ajoutée en fusionnant les deux fichiers du dataset.

## Les autres variables du dataset

Les autres variables du dataset sont quantitatives :

- fixed acidity
- volatile acidity
- citric acid
- residual sugar
- chlorides
- free sulfur dioxide
- total sulfur dioxide
- density
- pH
- sulphates
- alcohol

Leurs distributions suivent des courbes en cloche.

Certaines variables peuvent présenter des légères asymétries ou des valeurs aberrantes.

Exemple avec la variable `volatile acidity` :

![](./eda/eda_numerique_volatile%20acidity.png)

## EDA complete

L'EDA complète est disponible dans le [notebook](../src/notebook.ipynb).