# Multimodal Product Intelligence System

## Parcours pédagogique en notebooks

Le code à lire et à exécuter est désormais présenté dans les notebooks `01_data_audit.ipynb` à `06_evaluation.ipynb`.
Chaque cellule de code est précédée d’une explication simple en français.
Les calculs sont visibles dans les cellules, sans appel caché au pipeline de `src`.
Voir [le guide de lecture](docs/LECTURE_NOTEBOOKS.md) pour l’ordre, les dépendances et les fichiers produits.
Les anciens scripts restent présents pour compatibilité ; cette reprise ne les présente pas comme réécrits.

Prototype de recherche multimodale, recommandation par contenu et prédiction de clic sur un catalogue commun. Le MVP repose sur des contenus vidéo MicroLens et prépare une adaptation à un catalogue de produits.

## Aperçu réel

![Courbes CTR générées](reports/figures/ctr_curves.png)

## Fonctionnalités et état

- Recherche visuelle sur embeddings CLIP fournis et recommandations KNN reproductibles.
- Comparaison tags, image, TF-IDF et fusion multimodale ; exemples sauvegardés.
- Couverture historique étendue aux 91 717 items sources : les similarités d'historique couvrent 100 % des expositions, contre 4,3 % dans la première version.
- Baseline de taux moyen, régressions logistiques, boosting tabulaire, ablations et ensemble évalués.
- Démonstration d'un même contenu : voisins et probabilité de clic d'un événement sauvegardé.
- Application Streamlit : voisins, score de clic interactif sur un historique fictif, métriques et limites (`streamlit run app/streamlit_app.py`).
- Images brutes, chargement d'une nouvelle image et pertinence visuelle : non validés.

## Architecture

Parquet source → audit et sous-catalogue → split temporel par contenus → features historiques et multimodales → CTR et évaluation. Le même sous-catalogue alimente les index KNN et la démonstration.

La logique est dans `src/`, le notebook sert de présentation. Aucun service externe nécessaire à l’exécution locale.

## Données et méthodologie

Le catalogue réel contient des vidéos MicroLens. Les images brutes ne sont pas disponibles dans les ressources reliées aux identifiants : le module visuel interroge les embeddings CLIP RN50 déjà fournis. L’extraction locale, la recherche par nouvelle image et les vignettes ne sont pas validées. Les titres et tags sont disponibles. Aucun résultat de ce benchmark ne prouve une performance sur des produits marchands.

Sous-catalogue uniforme de 4 000 contenus, graine 42, sans stratification par label. Toutes les interactions du train officiel ciblant ce catalogue sont lues par lots. Après déduplication des triplets utilisateur/contenu/date, les quantiles temporels 70 % et 85 % fixent les frontières. Une permutation indépendante des contenus répartit les groupes 70/15/15 : seules les interactions compatibles avec le groupe ET la fenêtre temporelle sont conservées. Les interactions écartées et les taux de clic sont audités. Ce protocole exigeant mesure de nouveaux contenus dans le futur. Les utilisateurs peuvent apparaître dans plusieurs splits. Les historiques fournis sont filtrés strictement avant l’exposition et la cible en est retirée. Les embeddings de contenus futurs peuvent exister comme métadonnées sans labels ; leur présence dans un historique antérieur n’est pas une utilisation du label futur. Aucun scaler CTR n’est ajusté hors train.

Le CTR tabulaire utilise le nombre de tags, la longueur du titre, le logarithme de la longueur d’historique et un indicateur de couverture. Les variantes image et texte utilisent chacune trois similarités candidat/historique : cosinus au profil moyen normalisé, maximum et moyenne. La fusion concatène ces dix features. Les variantes image/texte mesurent donc ces résumés de similarité et non toute la capacité des embeddings. L’historique est limité aux vingt derniers événements valides et aux vecteurs connus du sous-catalogue. likes_level et views_level sont exclus à cause de leur provenance temporelle inconnue. Aucun taux de clic par utilisateur ou contenu n’est créé.

Source : [dépôt officiel du challenge](https://github.com/reczoo/WWW2025_MMCTR_Challenge). Version x2 ; le dépôt signale une fuite dans x1. Les conditions de redistribution des données et médias doivent être vérifiées séparément de la licence du code officiel. Voir `data/README.md` et `docs/DATA_DICTIONARY.md`.

## Modèles et résultats vérifiés

| model               | split      |   log_loss |   roc_auc |   average_precision |    brier |
|:--------------------|:-----------|-----------:|----------:|--------------------:|---------:|
| mean_rate           | validation |   0.454745 |  0.5      |            0.167725 | 0.140345 |
| mean_rate           | test       |   0.470131 |  0.5      |            0.178584 | 0.146966 |
| logistic_tabular    | validation |   0.455063 |  0.514210 |            0.184504 | 0.140453 |
| logistic_tabular    | test       |   0.470749 |  0.493613 |            0.179790 | 0.147177 |
| logistic_image      | validation |   0.453016 |  0.558737 |            0.193317 | 0.139936 |
| logistic_image      | test       |   0.477804 |  0.487100 |            0.170557 | 0.149440 |
| logistic_text       | validation |   0.456580 |  0.491826 |            0.170769 | 0.140907 |
| logistic_text       | test       |   0.471523 |  0.502925 |            0.180859 | 0.147397 |
| logistic_multimodal | validation |   0.453345 |  0.557971 |            0.187932 | 0.140083 |
| logistic_multimodal | test       |   0.478320 |  0.490453 |            0.180135 | 0.149503 |
| boosting_tabular    | validation |   0.464992 |  0.504572 |            0.181598 | 0.144034 |
| boosting_tabular    | test       |   0.483936 |  0.496198 |            0.207707 | 0.150812 |
| ensemble_candidate  | validation |   0.455854 |  0.549757 |            0.201131 | 0.140737 |
| ensemble_candidate  | test       |   0.475999 |  0.494865 |            0.188248 | 0.148875 |

Après extension de la couverture historique, la régression logistique sur similarités image améliore la Log Loss de validation (0,4530 contre 0,4547 pour le taux moyen, AUC 0,559 contre 0,500) et est retenue selon le critère fixé à l'avance. Ce gain ne se confirme pas sur le test (AUC 0,487), dont tous les contenus sont inédits dans ce protocole : le résultat doit être présenté tel quel. La fusion multimodale reste légèrement derrière l'image seule et l'ensemble est rejeté. L'ablation couverture 4,3 % contre 100 % est dans `reports/metrics/ablation_coverage.csv`. La PR est rapportée par Average Precision (AP), pas par aire trapézoïdale ; le taux de clic donne son repère naïf. Aucun intervalle de confiance n'a été calculé, et de petits écarts ne doivent pas être surinterprétés.

KNN exact avec distance cosinus, vecteurs normalisés et retrait de la requête. Comparaison : tags seuls, CLIP seul, TF-IDF des titres seul, et concaténation normalisée tags/CLIP/BERT à poids égaux. La démonstration rapide utilise une fusion CLIP/BERT à poids égaux, distincte de l’ablation à trois modalités. K=5 fixe la taille de présentation, sans prétention d’optimalité. L’index est construit sur le catalogue complet connu ; le vocabulaire TF-IDF n’intervient pas dans le CTR. Aucune Precision@K, Recall@K ou NDCG n’est annoncée : les tags ne constituent pas des jugements indépendants de pertinence et les négatifs du challenge ne sont pas des jugements exhaustifs du catalogue.

## Analyse des erreurs

Les fichiers error_examples.csv et segments.csv exposent les négatifs les plus scorés, les positifs les moins scorés et la qualité selon la disponibilité de l'historique. Avec le modèle image retenu, le gain se concentre sur la fenêtre de validation ; sur le test aux contenus inédits, les similarités d'historique n'apportent rien, ce qui pointe la limite principale : la généralisation à de nouveaux contenus. Pour la recherche, vérifier manuellement les trois requêtes fixes dans retrieval_examples.json : noter 0 (hors sujet), 1 (thème proche), 2 (fortement similaire), séparément pour le titre et, lorsque disponibles, les images. Sans vignettes, seule la cohérence textuelle peut être examinée ; la pertinence visuelle reste non validée.

## Installation et exécution

Python 3.14.6 utilisé. Un environnement Python 3.12 ou ultérieur avec des roues compatibles convient ; les versions effectivement exécutées sont consignées dans `reports/metrics/run_metadata.json` et `requirements-lock.txt`.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements-lock.txt
python -m src.run --config configs/baseline.json --source-root "CHEMIN/compet"
python -m pytest tests -q
python -m src.demo
python -m src.report
```

Sur la machine actuelle, utiliser `& C:/Users/imans/anaconda3/python.exe` à la place de `python`. `configs/baseline.json` contient déjà le chemin local inspecté. Le parcours notebook exige d'exécuter 01 puis 02 avant 03 à 06 ; les notebooks 05 et 06 reconstituent à l'identique les métriques du CTR. `python -m src.demo --item-id ID --k 5` permet une autre requête du sous-catalogue.

```powershell
streamlit run app/streamlit_app.py
```

L'application Streamlit lit les fichiers produits par les notebooks (`data/processed/notebooks/`). Elle propose la recherche de voisins par représentation, un score de clic interactif construit sur un historique fictif, le tableau des métriques et la liste des limites.

## Structure

- `configs/baseline.json` : graine, taille, sources, K et drapeau de couverture étendue.
- `src/data.py`, `features.py` : chargement (y compris vecteurs de tous les items), split et features.
- `src/run.py` : modèles, ablations, métriques et preuves.
- `src/retrieval.py`, `demo.py` : KNN et exemple complet.
- `notebooks/01_data_audit.ipynb` à `06_evaluation.ipynb` : parcours principal commenté.
- `app/streamlit_app.py` : démonstration en ligne locale.
- `reports/metrics/`, `reports/figures/` : résultats réels.
- `docs/` : inventaire, décisions, dictionnaire et fiche modèle.
- `tests/` : fuite temporelle, contenus disjoints, historique et voisins.

## Limites et suite

La recherche retourne des voisins mais sa pertinence visuelle reste à valider sur les médias réels. Le gain CTR image est démontré sur validation mais pas sur le test aux contenus inédits. Pas d'intervalle de confiance ni de comparaison au leaderboard. Le test local est désormais ouvert : prévoir un nouveau test fermé pour les prochaines expériences. Le pic mémoire n'est pas mesuré précisément ; le chargement des vecteurs complets demande environ 700 Mo de RAM.

Priorités restantes : évaluation manuelle des voisins avec des images autorisées, modèle multimodal plus riche si un nouveau protocole fermé le justifie. Fine-tuning et Roboflow restent conditionnels. La publication GitHub reste à faire : le dépôt est prêt en local, sans données lourdes ni secrets.

## Auteur

Ibrahim MOUSSA MANSOUR, étudiant en Master Web Intelligence et Science des Données, en double diplôme avec l’Institut Galilée de l’Université Sorbonne Paris Nord. Projet de démonstration Data et IA.
