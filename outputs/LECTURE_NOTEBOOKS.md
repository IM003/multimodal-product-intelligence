# Lire et exécuter le projet pas à pas

Le parcours principal est maintenant dans les six notebooks du dossier `notebooks`.
Le code des calculs est visible dans les cellules : aucun notebook ne délègue le pipeline à une fonction cachée dans `src`.
Les anciens scripts Python restent disponibles pour compatibilité ; leur réécriture n’est pas revendiquée.

## Ordre de lecture

1. `01_data_audit.ipynb` : fichiers sources, tirage du catalogue, audit et séparation des données.
2. `02_feature_engineering.ipynb` : vecteurs normalisés, historiques antérieurs et features.
3. `03_cbir.ipynb` : une requête visuelle détaillée avec KNN.
4. `04_recommender.ipynb` : comparaison tags, image, texte et fusion.
5. `05_ctr_models.ipynb` : baseline, entraînement, validation et sélection.
6. `06_evaluation.ipynb` : test final, courbes, erreurs et exemple complet.

Dans Jupyter ou VS Code, choisir le noyau Anaconda qui possède les dépendances, puis exécuter les cellules de haut en bas. Sur cette machine, il s’agit de `C:/Users/imans/anaconda3/python.exe`.

Le fichier `configs/baseline.json` indique où sont les données sources. Modifier seulement `source_root` si leur emplacement change.
Les intermédiaires des notebooks sont dans `data/processed/notebooks/`, les métriques dans `reports/notebook_metrics/` et les courbes dans `reports/notebook_figures/`.
Ils sont séparés des anciens résultats pour conserver la référence de comparaison.

## Comment travailler pour comprendre

Lire le texte avant chaque cellule. Exécuter la cellule et examiner les dimensions, les premières lignes ou les métriques affichées. Les `assert` vérifient les hypothèses importantes : si l’un échoue, comprendre la cause avant de continuer.

Les deux petites fonctions du parcours évitent seulement de répéter le calcul des similarités et celui des métriques. Les calculs eux-mêmes sont écrits dans le notebook.
NumPy réalise les opérations sur les vecteurs, pandas manipule les tables et scikit-learn entraîne les modèles. Les noms de variables sont en anglais ; les explications sont en français.

## État des résultats

Cette reprise change la présentation du code, pas les données, les paramètres ou le protocole.
Elle n’améliore pas le CTR et ne complète pas la validation visuelle manquante.
Les versions et les contrôles d’équivalence sont enregistrés dans `reports/verification/`.
