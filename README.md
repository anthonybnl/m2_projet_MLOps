# Projet MLOps - M2 Data Engineering & AI

Projet MLOps dans le cadre du M2 Data Engineering & AI de l'EFREI

Dataset : [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)

## Données

Notre dataset consiste en des informations sur la qualité de différents vins, avec des caractéristiques chimiques et organoleptiques.

Nous avons 6497 lignes dans notre dataset.

Cible de notre analyse : `bon_vin` (variable binaire, 0 ou 1).  
C'est une colonne calculée qui prend la valeur `1` si la qualité du vin (note entiètre sur 10 ) est supérieure ou égale à 7, et `0` sinon.

**Proportion de bons vins : `19.7%`**. Les classes sont donc légèrement déséquilibrées.

Lien vers l'EDA : [EDA](doc/EDA.md)

## Métriques

Pour nous le cas postitif correspond à un bon vin (`bon_vin` = 1).

Nous allons chercher à maximiser la précision de la prédiction des bons vins. Le but est que si notre modèle prédit qu'un vin est bon, il ait une forte probabilité que ce soit effectivement le cas.