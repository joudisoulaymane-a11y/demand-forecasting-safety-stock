# demand-forecasting-safety-stock
Demand forecasting (naive, Holt-Winters, LightGBM) and safety stock sizing, validated by replaying an (R, S) inventory policy on Kaggle retail sales.

# Prévision de la demande et stock de sécurité

Ce projet montre qu'**une meilleure prévision de la demande réduit le stock nécessaire pour un même niveau de service**. Trois modèles de prévision (naïf saisonnier, Holt-Winters, LightGBM) sont comparés sur les ventes réelles du jeu Kaggle *Store Item Demand Forecasting Challenge*, puis chaque prévision est transformée en stock de sécurité et testée par rejeu d'une politique de réapprovisionnement sur la demande réelle.

## Résultats en bref

Sur 20 séries tirées au hasard, période de test du 02/10 au 31/12/2017, service cible de 95 % :

| | Naïf saisonnier | Holt-Winters | LightGBM |
|---|---|---|---|
| Erreur de prévision sur 12 jours (WAPE) | 0,087 | 0,082 | **0,035** |
| Stock de sécurité (jours de demande) | 1,64 | 1,61 | **0,84** (−49 %) |
| Stock moyen (jours de demande) | 5,53 | 5,44 | **4,42** (−20 %) |
| Service par cycle obtenu | 0,975 | 0,975 | 0,983 |

LightGBM divise l'erreur par plus de 2, réduit le stock de sécurité de moitié et le stock moyen d'un cinquième, avec un service comparable (0,983 contre 0,975). Les résultats sont les mêmes sur trois tirages de séries différents (voir [Robustesse](#robustesse)).


## Données

Fichier `train.csv` du jeu Kaggle *Store Item Demand Forecasting Challenge* : 913 000 lignes (date, magasin, article, ventes), 10 magasins × 50 articles = 500 séries, du 01/01/2013 au 31/12/2017, sans valeur manquante.

- Ventes moyennes de 52 par jour et par série.
- **Saisonnalité hebdomadaire forte :** lundi 0,79, dimanche 1,19 (par rapport à la moyenne).
- **Saisonnalité annuelle forte :** janvier 0,68, juillet 1,28.
- **Croissance :** +35 % entre 2013 et 2017 (ventes moyennes de 43,5 à 58,8).

Le fichier `test.csv` de Kaggle ne contient pas les ventes (période de 2018) : il n'est pas utilisé. La période de test est donc les 91 derniers jours de `train.csv`. Le jeu ne contient pas de prix : la classification ABC se fait sur le volume des ventes.

## Méthode

**Découpage dans le temps** (jamais aléatoire) : entraînement jusqu'au 02/10/2016, validation du 03/10/2016 au 01/10/2017, test du 02/10 au 31/12/2017.

**Politique étudiée :** revue périodique (R, S) avec R = 7 jours et un délai de livraison L = 5 jours, ventes perdues. Ce qui compte est la demande cumulée sur la période de protection H = L + R = 12 jours.

1. **Prévision de la demande cumulée sur 12 jours**, chaque semaine :
   - *naïf saisonnier* : chaque jour est prévu par le même jour de la semaine déjà observé ;
   - *Holt-Winters* : additif, tendance amortie, saisonnalité hebdomadaire, réajusté à chaque revue sur les 730 derniers jours ;
   - *LightGBM* : modèle direct dont la cible est la demande cumulée sur 12 jours, normalisée par la moyenne des 28 derniers jours (un seul modèle pour toutes les séries). Variables : 14 retards, sommes sur 7, 14 et 91 jours, **la même fenêtre de 12 jours l'an dernier**, jour de la semaine, position dans l'année et niveau de la série.
2. **Stock de sécurité** = z × erreur-type (RMSE) du modèle sur la période de validation, où z est le quantile de la loi normale du service cible. L'erreur est celle de la demande cumulée sur 12 jours : elle tient compte de la corrélation des erreurs d'un jour à l'autre.
3. **Rejeu** sur la demande réelle de la période de test : à chaque revue, la remise à niveau est S = prévision sur 12 jours + stock de sécurité. On mesure le stock moyen, le taux de service par cycle (aucune vente perdue le dernier jour avant l'arrivée d'une commande) et le taux de remplissage.
4. **ABC/XYZ** sur l'année qui précède le test : ABC par part cumulée du volume (80 % et 95 %), XYZ par tiers du coefficient de variation hebdomadaire.

## Validation

`validation.py` vérifie avant tout calcul :

- la prévision naïve est exacte sur une demande parfaitement périodique ;
- le rejeu avec des prévisions parfaites donne 100 % de service ;
- le rejeu se dégrade avec des prévisions trop basses et se rétablit avec du stock de sécurité ;
- **aucune fuite de données** : les variables de LightGBM à une date t ne changent pas quand on modifie les ventes futures ;
- l'ABC/XYZ n'utilise que les données antérieures à la période de test.

## Résultats détaillés

**Précision des prévisions de la demande cumulée sur 12 jours** (20 séries) :

| Modèle | Période | MAE | RMSE | WAPE |
|---|---|---|---|---|
| Naïf saisonnier | validation | 46,5 | 63,2 | 0,066 |
| Naïf saisonnier | test | 57,5 | 81,2 | 0,087 |
| Holt-Winters | validation | 45,7 | 62,5 | 0,065 |
| Holt-Winters | test | 54,4 | 77,1 | 0,082 |
| LightGBM | validation | 24,9 | 31,7 | 0,035 |
| LightGBM | test | 23,1 | 31,3 | 0,035 |

**Rejeu sur la période de test** (stocks en jours de demande moyenne, 240 cycles de revue par ligne) :

| Service cible | Modèle | Stock de sécurité | Stock moyen | Service obtenu | Remplissage |
|---|---|---|---|---|---|
| 90 % | Naïf saisonnier | 1,28 | 5,16 | 0,938 | 0,997 |
| 90 % | Holt-Winters | 1,26 | 5,07 | 0,938 | 0,997 |
| 90 % | LightGBM | 0,65 | 4,22 | 0,967 | 0,999 |
| 95 % | Naïf saisonnier | 1,64 | 5,53 | 0,975 | 0,999 |
| 95 % | Holt-Winters | 1,61 | 5,44 | 0,975 | 0,999 |
| 95 % | LightGBM | 0,84 | 4,42 | 0,983 | 1,000 |
| 98 % | Naïf saisonnier | 2,05 | 5,97 | 0,992 | 1,000 |
| 98 % | Holt-Winters | 2,01 | 5,87 | 0,996 | 1,000 |
| 98 % | LightGBM | 1,05 | 4,64 | 0,992 | 1,000 |

La courbe ci-dessus compare les modèles **à service obtenu égal** : LightGBM est plus bas, donc il demande moins de stock pour le même service. Par exemple, pour un service cible de 90 %, LightGBM atteint 0,967 avec 4,22 jours de stock, alors que le naïf atteint 0,938 avec 5,16 jours.

**Stock de sécurité par classe ABC** (jours de demande, service cible de 95 %) :

| Modèle | A (13 séries) | B (5 séries) | C (2 séries) |
|---|---|---|---|
| Naïf saisonnier | 1,52 | 2,13 | 2,44 |
| Holt-Winters | 1,51 | 2,02 | 2,34 |
| LightGBM | 0,75 | 1,18 | 1,58 |

Les classes A sont de classe X ou Y (demande régulière) et les classes B et C de classe Z (plus variable) : le stock de sécurité exprimé en jours de demande est donc plus élevé pour les petites ventes.

## Robustesse

Le tirage de 20 séries parmi 500 est répété avec trois graines (`--seed 0`, `1`, `2`) :

| Graine | WAPE test naïf | WAPE test LightGBM | Stock de sécurité LightGBM contre naïf | Stock moyen LightGBM contre naïf |
|---|---|---|---|---|
| 0 | 0,087 | 0,035 | −49 % | −20 % |
| 1 | 0,082 | 0,036 | −50 % | −21 % |
| 2 | 0,086 | 0,037 | −49 % | −20 % |

## Lecture des résultats et limites

- **Le service obtenu dépasse la cible** (0,975 pour 0,95), surtout pour le naïf et Holt-Winters. En fin d'année la demande baisse, et ces modèles, qui ne tiennent pas compte de la saisonnalité annuelle, surestiment la demande (biais de −3,4 % pour le naïf, −3,0 % pour Holt-Winters, −1,5 % pour LightGBM). Le stock de sécurité estimé sur toute l'année de validation est donc trop prudent sur cette période. C'est pour cela que la comparaison à service obtenu égal (courbe) est la plus fiable.
- **LightGBM profite d'une information que Holt-Winters n'a pas** : la même fenêtre l'an dernier, qui capte la saisonnalité annuelle forte de ce jeu. La comparaison mesure donc l'apport de cette information avec un modèle d'apprentissage, pas seulement la complexité du modèle.
- **Précision des taux de service :** avec 240 cycles par ligne, l'incertitude sur un taux de service est d'environ ± 2 points. Les écarts de stock (−20 %) sont bien plus grands que cette incertitude.
- Un seul trimestre de test (octobre à décembre), 20 séries sur 500, un délai de livraison constant et une demande supposée à erreurs à peu près normales.
- Pas de coûts dans cette étude (le jeu ne contient pas de prix) : le résultat est exprimé en jours de stock.

## Exécution

```bash
pip install -r requirements.txt
python validation.py                                     # tests
python run_pipeline.py --series 20 --seed 0              # pipeline complet (environ 2 minutes 30)
python run_pipeline.py --series 20 --seed 1 --out results_seed1
python run_pipeline.py --series 20 --seed 2 --out results_seed2
python resume_graines.py                                 # tableau de robustesse
```

Les graines sont fixées : les résultats sont reproductibles. Le fichier `train.csv` (17 Mo) n'est pas dans le dépôt : il se télécharge sur Kaggle (page du *Store Item Demand Forecasting Challenge*, compte Kaggle nécessaire). 
## Contenu du dépôt

- `forecasting.py` : chargement, ABC/XYZ, modèles de prévision, métriques
- `replay.py` : rejeu de la politique (R, S)
- `run_pipeline.py` : pipeline complet
- `resume_graines.py` : robustesse sur plusieurs tirages
- `validation.py` : tests de validation
- `results/` : tableaux CSV et figures

## Auteur

Soulaymane JOUDI - Élève-ingénieur INSEA, Sciences de la Décision et Recherche Opérationnelle

Contact : joudisoulaymane@gmail.com
