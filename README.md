# Multimodal Product Intelligence

Système multimodal de compréhension de catalogue : représentation de contenus à partir de leurs images, textes et attributs, recherche de contenus similaires, recommandation content-based et prédiction de la probabilité de clic. Implémenté et évalué de bout en bout sur les données réelles du challenge [WWW2025 MMCTR](https://github.com/reczoo/WWW2025_MMCTR_Challenge) (MicroLens-1M).

## 1. Problème et valeur

Une plateforme de contenu doit répondre à trois questions quotidiennes : « ce contenu ressemble à quoi ? », « que proposer ensuite ? » et « quelles chances de clic sur cet exposé ? ». Ce projet construit un socle unique qui répond aux trois avec les mêmes données et le même protocole d'évaluation :

- **Recherche par le contenu (CBIR)** : retrouver les contenus visuellement ou sémantiquement proches d'un contenu requête ;
- **Recommandation content-based** : recommander des contenus proches par KNN sur plusieurs représentations ;
- **Prédiction de clic (CTR)** : estimer la probabilité de clic d'une exposition à partir de signaux multimodaux, avec une comparaison honnête entre baselines et modèles enrichis.

La valeur principale est méthodologique : un pipeline reproductible, un protocole de découpage sans fuite, des baselines obligatoires et des résultats qui ne survendent rien.

## 2. Aperçu réel

![Courbes ROC et précision-rappel générées par le pipeline](reports/figures/ctr_curves.png)

Application de démonstration locale (Streamlit) : recherche de voisins par représentation, score de clic interactif, panneau de métriques.

```powershell
streamlit run app/streamlit_app.py
```

## 3. Fonctionnalités

- Chargement par lots des données sources (6,1 M d'interactions) sans chargement complet en mémoire ;
- Sous-catalogue déterministe de 4 000 contenus (graine 42) et audit de données complet ;
- Découpage temporel avec contenus disjoints entre train, validation et test ;
- Recherche KNN cosinus sur quatre représentations : tags, image (CLIP), texte (TF-IDF) et fusion ;
- Features CTR multimodales : similarités candidat/historique avec couverture de 100 % des historiques ;
- Baseline taux moyen, régressions logistiques par modalité, boosting tabulaire, moyenne d'ensemble testée puis rejetée ;
- Métriques sauvegardées en CSV/JSON, courbes ROC et précision-rappel, analyse d'erreurs ;
- Tests automatiques anti-fuite et démonstration reproductible ;
- Interface Streamlit lisant uniquement les fichiers produits par le pipeline.

## 4. Architecture

```
Parquet sources (interactions + items + embeddings)
        │
        ▼
Audit et sous-catalogue (graine fixe) ──► split temporel à contenus disjoints
        │
        ├──► Features historiques multimodales ──► modèles CTR ──► validation ──► sélection ──► test
        │
        └──► Index KNN (tags / image / texte / fusion) ──► CBIR et recommandations ──► exemples
```

- `notebooks/` : parcours principal commenté en français, de l'audit à l'évaluation ;
- `src/` : logique réutilisable (chargement, features, retrieval, exécution, rapport) ;
- `app/` : démonstration Streamlit ;
- `reports/` : métriques, figures et preuves d'exécution.

Le parcours de lecture recommandé est `notebooks/01_data_audit.ipynb` jusqu'à `06_evaluation.ipynb` : chaque cellule de code est précédée d'une explication et les calculs sont visibles.

## 5. Données et licence

| Élément | Valeur |
|---|---|
| Interactions (train officiel) | 6 155 540 événements, 900 000 utilisateurs, 74 745 contenus exposés |
| Items avec embeddings | 91 717 (BERT 768-d, CLIP RN50 1024-d, fournis par le challenge) |
| Sous-catalogue d'étude | 4 000 contenus, graine 42 |
| Échantillon d'étude | 275 365 interactions, taux de clic ~20 % |
| Splits | train 137 638 / validation 5 038 / test 5 650, frontières temporelles strictes, contenus disjoints |

Version x2 du challenge (la version x1 présente une fuite de labels signalée par les organisateurs). Les données sont des vidéos MicroLens, pas un catalogue marchand : aucune conclusion de ce dépôt ne s'applique directement au e-commerce sans adaptation. Les conditions de redistribution des données doivent être vérifiées séparément de la licence du code du challenge ; aucun média n'est redistribué ici. Détails : `data/README.md` et `docs/DATA_DICTIONARY.md`.

## 6. Méthodologie

**Découpage sans fuite.** Les quantiles temporels 70 % et 85 % fixent deux frontières ; une permutation indépendante des contenus répartit les groupes 70/15/15. Une interaction n'est conservée que si son contenu ET sa fenêtre temporelle correspondent au split : les modèles sont évalués sur des contenus jamais vus à l'entraînement. Les historiques sont filtrés strictement avant l'exposition et la cible en est retirée (vérifié par `assert` dans les tests).

**Features.** Tabulaires : nombre de tags, longueur du titre, logarithme de la longueur d'historique, indicateur d'historique disponible. Image et texte : trois similarités candidat/historique chacune (cosinus au profil moyen, maximum, moyenne), calculées avec les vecteurs des 91 717 items sources, ce qui porte la couverture des historiques de 4,3 % (première version, limitée au sous-catalogue) à 100 %. Aucune statistique de clic ou de popularité n'est utilisée : `likes_level` et `views_level` sont exclus car leur date de calcul est inconnue, et le scaler est ajusté uniquement sur le train.

**Choix des modèles.** La sélection se fait uniquement sur la Log Loss de validation, baseline inclus. Le test n'est évalué qu'une fois, après la décision. Toute nouvelle expérience devra réserver un nouveau test fermé.

## 7. Modèles comparés

| Modèle | Description |
|---|---|
| `mean_rate` | Baseline constante : taux de clic moyen du train |
| `logistic_tabular` | Régression logistique sur les 4 features tabulaires |
| `logistic_image` | Régression logistique sur les 3 similarités image/historique |
| `logistic_text` | Régression logistique sur les 3 similarités texte/historique |
| `logistic_multimodal` | Régression logistique sur la fusion des 10 features |
| `boosting_tabular` | HistGradientBoosting sur les features tabulaires |
| `ensemble_candidate` | Moyenne de probabilités de deux modèles, testée puis rejetée |

La recherche et la recommandation comparent quatre représentations KNN : tags binarisés, CLIP seul, TF-IDF des titres, fusion tags/CLIP/BERT à poids égaux.

## 8. Résultats vérifiés

Métriques issues de `reports/notebook_metrics/ctr_metrics.csv`, produites par l'exécution des notebooks :

| Modèle | Split | Log Loss | ROC-AUC | AP | Brier |
|:--------------------|:-----------|----------:|--------:|--------:|--------:|
| mean_rate | validation | 0,4547 | 0,500 | 0,1677 | 0,1403 |
| mean_rate | test | 0,4701 | 0,500 | 0,1786 | 0,1470 |
| logistic_tabular | validation | 0,4551 | 0,514 | 0,1845 | 0,1405 |
| logistic_tabular | test | 0,4707 | 0,494 | 0,1798 | 0,1472 |
| **logistic_image** | **validation** | **0,4530** | **0,559** | 0,1933 | 0,1399 |
| logistic_image | test | 0,4778 | 0,487 | 0,1706 | 0,1494 |
| logistic_text | validation | 0,4566 | 0,492 | 0,1708 | 0,1409 |
| logistic_text | test | 0,4715 | 0,503 | 0,1809 | 0,1474 |
| logistic_multimodal | validation | 0,4533 | 0,558 | 0,1879 | 0,1401 |
| logistic_multimodal | test | 0,4783 | 0,490 | 0,1801 | 0,1495 |
| boosting_tabular | validation | 0,4650 | 0,505 | 0,1816 | 0,1440 |
| boosting_tabular | test | 0,4839 | 0,496 | 0,2077 | 0,1508 |
| ensemble_candidate | validation | 0,4559 | 0,550 | 0,2011 | 0,1407 |
| ensemble_candidate | test | 0,4760 | 0,495 | 0,1882 | 0,1489 |

**Lecture honnête.** L'extension de la couverture historique fait émerger un vrai signal image sur la validation (Log Loss 0,4530 contre 0,4547 pour le baseline, AUC 0,559 contre 0,500) : `logistic_image` est retenu. Ce gain ne se confirme pas sur le test (AUC 0,487), dont tous les contenus sont inédits : la généralisation à de nouveaux contenus n'est pas acquise et c'est la limite principale du système. La fusion multimodale n'apporte pas de gain supplémentaire et l'ensemble est rejeté faute d'amélioration. L'ablation couverture 4,3 % contre 100 % est dans `reports/metrics/ablation_coverage.csv`. La classe positive étant minoritaire (~17 à 20 %), la Log Loss, l'AUC et l'Average Precision sont rapportées ; l'Accuracy seule ne serait pas interprétable.

Pour la recherche de voisins, aucune métrique de pertinence (Precision@K, NDCG) n'est annoncée : il n'existe aucun ground truth de pertinence indépendant. Les exemples reproductibles sont dans `reports/metrics/retrieval_examples.json` ; le protocole d'évaluation manuelle 0/1/2 (hors sujet, thème proche, fortement similaire) est prêt à être appliqué dès que des médias autorisés sont disponibles.

## 9. Analyse des erreurs

- `reports/notebook_metrics/error_examples.csv` : non-clics les plus scorés et clics les moins scorés du test ;
- `reports/notebook_metrics/segments.csv` : qualité par segment avec/sans historique disponible ;
- Constat principal : le gain du modèle image se concentre sur la fenêtre de validation et disparaît sur les contenus inédits du test, ce qui oriente la suite vers un protocole de généralisation à de nouveaux contenus plutôt que vers plus de complexité de modèle ;
- Échecs documentés de recherche : voisins cohérents par thème mais aucune validation visuelle possible (pas de médias sources reliés aux identifiants).

## 10. Installation et exécution

Testé avec Python 3.14 (Anaconda). Un environnement 3.12+ convient.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt

# 1. Pipeline complet : audit, split, features, modèles, métriques
python -m src.run --config configs/baseline.json --source-root "CHEMIN/vers/compet"

# 2. Démonstration reproductible (voisins + score CTR sur un exemple)
python -m src.demo

# 3. Parcours commenté : exécuter 01 puis 02, puis 03 à 06
jupyter lab notebooks

# 4. Application locale
streamlit run app/streamlit_app.py

# 5. Tests (fuite temporelle, contenus disjoints, historiques, voisins)
python -m pytest tests -q
```

`configs/baseline.json` contient la graine, la taille du catalogue, le K et le chemin des sources. Aucune clé ni variable d'environnement n'est nécessaire.

## 11. Structure du dépôt

```
multimodal-product-intelligence/
  README.md                  Ce fichier
  HANDOFF.md                 État exact du projet et passation
  requirements.txt           Dépendances
  configs/                   Configurations des expériences
  data/processed/            Intermédiaires (ignorés par Git)
  notebooks/                 Parcours principal 01 à 06
  src/                       Chargement, features, retrieval, CTR, rapport
  app/                       Démonstration Streamlit
  reports/metrics/           Métriques, exemples, ablations
  reports/figures/           Courbes générées
  docs/                      Inventaire, décisions, dictionnaire, fiche modèle
  tests/                     Tests anti-fuite et cohérence
```

## 12. Limites

- Les données sont des vidéos MicroLens : la transposition à un catalogue produit n'est pas démontrée ;
- Aucune image source reliée aux identifiants : la recherche visuelle repose sur les embeddings CLIP fournis, sans vignettes ni validation visuelle, et le chargement d'une nouvelle image n'est pas pris en charge ;
- Le gain CTR image est démontré sur validation mais pas sur le test aux contenus inédits ;
- Les features CTR résument l'historique en quelques similarités et n'exploitent pas toute l'information des embeddings ;
- Pas d'intervalle de confiance ni de comparaison au leaderboard : le protocole local, plus exigeant, n'est pas comparable ;
- Les agrégats de popularité (`likes_level`, `views_level`) sont exclus ; aucune statistique dépendante des labels n'est utilisée.

## 13. Roadmap

1. Obtenir des médias autorisés reliés aux identifiants, ajouter les vignettes et l'évaluation visuelle manuelle 0/1/2 ;
2. Nouveau benchmark à test fermé, features d'historique plus riches (suite complète plutôt que résumés, fenêtres temporelles) ;
3. Modèle CTR multimodal entraîné sur les embeddings bruts si les ablations le justifient ;
4. Fine-tuning conditionnel (Roboflow) uniquement si une tâche annotée crée une valeur mesurable ;
5. Version Streamlit avec recherche par image uploadée.

## 14. Auteur

**Ibrahim MOUSSA MANSOUR**, étudiant en Master 2 Web Intelligence et Science des Données (Fès), en double diplôme avec l'Institut Galilée de l'Université Sorbonne Paris Nord. Cofondateur et responsable technique de PULSAR Consulting, trois ans d'expérience en développement d'applications (FlutterFlow, Supabase). Recherche un PFE en Data ou Intelligence Artificielle.

[Profil GitHub](https://github.com/IM003)
