# Inventaire initial

Inspection du 28 novembre 2026. Aucun fichier source déplacé ou modifié.

## Ressources locales

| Notebook | Cellules exécutées / code | Erreurs sauvegardées | Réemploi |
|---|---:|---:|---|
| C:\Users\imans\Desktop\EID2\EtiqueAlgo\tp1.ipynb | 15 / 15 | 0 | ensemble, feature |
| C:\Users\imans\Desktop\EID2\SDN\TP\MOUSSA-MANSOUR-IBRAHIM-Tutorial2-Deep-Learning1.ipynb | 14 / 22 | 1 | classification, feature, gradient |
| C:\Users\imans\Desktop\EID2\SDN\TP\MOUSSA-MANSOUR-IBRAHIMTutorial3-Deep Learning.ipynb | 23 / 23 | 0 | feature |
| C:\Users\imans\Desktop\EID2\SDN\TP\MOUSSA_MANSOUR_Ibrahim.ipynb | 14 / 15 | 1 | ensemble, feature |
| C:\Users\imans\Desktop\EID2\SDN\TP\MOUSSA_MANSOUR_IBRAHIM_Tutorial_4_Deep_Learning.ipynb | 0 / 13 | 0 | feature, gradient |
| C:\Users\imans\Desktop\EID2\SDN\TP\Solution\TP5_Solution.ipynb | 9 / 9 | 0 | classification |
| C:\Users\imans\Desktop\EID2\ImageMining\AT1\retrieve.ipynb | 6 / 7 | 0 | feature |
| C:\Users\imans\Desktop\EID2\ImageMining\AT3\Atelier_classification_deepLearning.ipynb | 0 / 61 | 0 | classification, ensemble |
| C:\Users\imans\Desktop\EID2\ImageMining\AT2\MOUSSA_MANSOUR_Ibrahim_Atelier_Classification\Atélier2.ipynb | 9 / 10 | 0 | classification, ensemble, feature, KNN |
| C:\Users\imans\Desktop\EID2\ImageMining\AT1\AT1_MOUSSA_MANSOUR_IBRAHIM\Atélier1_CBIR.ipynb | 18 / 18 | 0 | CBIR, feature |
| C:\Users\imans\Desktop\EID2\Image Mining\AT1\retrieve.ipynb | 5 / 6 | 0 | feature |
| C:\Users\imans\Documents\ChatGPT\EVALTP\P1_CNN.ipynb | 0 / 61 | 0 | classification, ensemble |
| C:\Users\imans\Documents\ChatGPT\EVALTP\Recommender_system.ipynb | 5 / 6 | 1 | recommender, NearestNeighbors |
| C:\Users\imans\Documents\ChatGPT\EVALTP\Tutorial  4 - Deep Learning.ipynb | 0 / 12 | 0 | feature, gradient |
| C:\Users\imans\Documents\ChatGPT\EVALTP\TP_caracteristiques_simple\TP_caracteristiques_simple.ipynb | 16 / 16 | 0 | ensemble, feature, KNN |
| C:\Users\imans\Downloads\colle_TP.ipynb | 0 / 2 | 0 | feature |
| C:\Users\imans\Downloads\MOUSSA_MANSOUR_IBRAHIM_TP2.ipynb | 9 / 9 | 0 | feature |
| C:\Users\imans\Downloads\TP3_MOUSSA_MANSOUR_IBRAHIM.ipynb | 13 / 16 | 0 | CBIR, feature, gradient, KNN |
| C:\Users\imans\Downloads\TP_Features_Ingineering.ipynb | 17 / 17 | 0 | ensemble, feature |
| C:\Users\imans\Downloads\Tutorial  0 - Deep Learning.ipynb | 66 / 66 | 1 | feature, gradient |
| C:\Users\imans\Downloads\Tutorial  5 - Deep Learning.ipynb | 0 / 8 | 0 | ensemble |
| C:\Users\imans\Downloads\TP_featuresEngineer\TP_Features_Ingineering.ipynb | 17 / 17 | 0 | ensemble, feature |

Ces compteurs décrivent les sorties conservées, pas une réexécution. Les notebooks CBIR et feature engineering contiennent des sorties sans erreur sauvegardée ; le recommender conserve une erreur. Réutiliser les principes de normalisation, distance et KNN, sans recopier les chargements Colab ni les jeux de données sans rapport.

## Données

Base : `C:/Users/imans/Desktop/EID2/WebMining/compet`.

- `item_raw_feature.parquet` : 91 717 contenus, titres, tags, BERT 768, CLIP RN50 1024, environ 619 Mo.
- `WWW2025_MMCTR_Challenge-main/data/MicroLens_1M_x2/train.parquet` : 6 155 540 interactions, environ 252 Mo.
- `valid.parquet` : 340 220 interactions labellisées.
- `test_unlabeled.parquet` : 343 025 interactions, cible nulle dans les premières lignes inspectées ; exclu de toute métrique.
- `item_info.parquet` : 91 718 lignes, padding 0 et embeddings fusionnés 128. Non retenus : provenance de la réduction non vérifiée.
- Archive originale déjà disponible, aucun téléchargement de données nécessaire.

Les contenus sont des vidéos MicroLens, pas des produits marchands. Aucun fichier image source relié aux identifiants n’a été identifié dans le dossier du challenge. La recherche visuelle peut exploiter les embeddings fournis ; chargement d’une nouvelle image et affichage des vignettes restent conditionnés à ces sources.

## Environnement

`C:/Users/imans/anaconda3/python.exe` possède numpy, pandas, pyarrow, scikit-learn, matplotlib et pytest. Le runtime Codex ne possède pas les bibliothèques ML nécessaires. Installation réseau refusée, aucune installation effectuée.

## Instructions et limites de recherche

Aucun AGENTS.md trouvé dans le dossier courant ou ses parents inspectés, ni dans les dossiers pédagogiques pertinents. Quelques sous-dossiers d’outils de projets sans rapport sont inaccessibles. Les instructions Ermis de Downloads sont étrangères à ce projet et aucun fichier de ce dossier n’est modifié.

Aucun export Roboflow ou résultat personnel MMCTR exécuté retrouvé dans les emplacements ciblés. Des fichiers peuvent exister ailleurs.

## Chemin critique

1. Sous-catalogue déterministe et audit en lecture par lots.
2. Split temporel avec groupes de contenus disjoints et historique strictement antérieur.
3. Taux moyen, logistique, modèle tabulaire, ablations multimodales sur les mêmes lignes.
4. Recherche cosinus/KNN, exemples réels et évaluation qualitative explicite.
5. Rapport, tests de fuite, démonstration reproductible et passation.
