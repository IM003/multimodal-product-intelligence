# Passation : état vérifié du 28 novembre 2026

## Résultat

Socle exécutable sur les données réelles locales, sans modification des sources. Le MVP complet n’est pas encore accepté : images brutes et pertinence visuelle non validées, aucun gain CTR multimodal démontré, pas d’interface en ligne.

## Emplacements

- Projet : `C:/Users/imans/Documents/Codex/2026-11-28/multimodal-product-intelligence`.
- Sources : `C:/Users/imans/Desktop/EID2/WebMining/compet`.
- Python vérifié : `C:/Users/imans/anaconda3/python.exe` (3.14.6).
- Le runtime Codex contient pandas/numpy mais pas les dépendances ML. L’installation réseau a échoué et l’accès étendu a été rejeté par la politique de session. Anaconda a permis de poursuivre sans installation.

## Travail terminé et preuves

- Inventaire des notebooks et données : `docs/INVENTORY.md`. Sorties enregistrées inspectées, notebooks originaux non réexécutés et non modifiés.
- Lecture par lots de 6 155 540 interactions source : 900 000 utilisateurs, 74 745 contenus exposés, taux de clic 20 %.
- Sous-catalogue de 4 000 contenus, graine 42 ; 275 365 événements filtrés, aucun doublon sur utilisateur/contenu/date dans cet échantillon. Pas de valeur nulle sur les champs inspectés du sous-ensemble.
- Split temporel ET contenus disjoints : 137 638 train, 5 038 validation, 5 650 test. 127 039 événements écartés par ce protocole. Voir `reports/metrics/data_audit.json` et les manifestes locaux ignorés par Git.
- Historiques strictement antérieurs et cible exclue ; zéro entrée future ou cible détectée dans les lignes conservées. Couverture des vecteurs historiques : environ 4,3 à 4,5 %.
- Taux moyen, logistiques tabulaire/image/texte/fusion, boosting et ensemble comparés sur les mêmes splits. Voir `reports/metrics/ctr_metrics.csv`, `selection.json`, courbes ROC/PR et métadonnées.
- Choix par Log Loss de validation : `mean_rate`. Validation : 0,454745 ; test : 0,470131 ; AUC test : 0,50. La fusion n’améliore pas le baseline. L’ensemble est rejeté.
- Recherche KNN cosinus avec retrait de la requête : tags, image CLIP, texte TF-IDF, fusion tags/CLIP/BERT. Trois requêtes fixes par représentation dans `retrieval_examples.json`.
- Démo complète d’un même contenu : voisins CLIP, recommandations CLIP/BERT et score CTR sauvegardé, via `python -m src.demo`. Le score est constant : environ 0,195135.
- Six tests réussis. Trois cellules du notebook de démonstration réellement exécutées sans erreur. Une alerte Windows/ZMQ non bloquante est survenue ; aucune cellule en échec.
- Figure CTR inspectée visuellement. Rapport HTML généré, pas de vérification de son rendu dans un navigateur.
- Documentation : README, décisions, dictionnaire, fiche modèle, notes d’entretien. Aucune publication, aucun déploiement, aucun commit effectué.

## Commandes exécutées

```powershell
& C:/Users/imans/anaconda3/python.exe -X utf8 work/inspect_resources.py
& C:/Users/imans/anaconda3/python.exe -X utf8 work/write_inventory.py
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
& C:/Users/imans/anaconda3/python.exe -X utf8 -m src.run --config configs/baseline.json
& C:/Users/imans/anaconda3/python.exe -X utf8 -m src.report
& C:/Users/imans/anaconda3/python.exe -X utf8 -m pytest tests -q
& C:/Users/imans/anaconda3/python.exe -X utf8 work/verify_notebook.py
```

Les scripts `work/` sont des aides d’inventaire et de vérification, ignorées par Git. Pour reproduire le produit, utiliser `src.run`, `src.demo`, `src.report` et les tests. Les versions principales sont dans `requirements-lock.txt` et les métadonnées d’exécution. Les dépendances transitives non listées seront résolues par pip.

Le premier run excluait par erreur le taux moyen de la sélection des candidats. Correction : le comparer selon la même validation. Second run identique en données et modèles ; aucun hyperparamètre modifié après lecture du test. Le test est maintenant ouvert : ne pas l’utiliser pour de nouveaux choix. La configuration des fractions a ensuite été raccordée explicitement à la fonction de split, sans changer les valeurs ni le protocole.

## Fichiers créés

`src/{data,features,retrieval,run,demo,report}.py`, `src/__init__.py`, `tests/test_pipeline.py`, `configs/baseline.json`, `.gitignore`, les deux fichiers de dépendances, `README.md`, `HANDOFF.md`, `docs/*.md`, `data/README.md`, notebook de démo, rapports et livrables `outputs/`. Aucun fichier extérieur au projet modifié.

## Limites et critères encore non satisfaits

- Données MicroLens vidéo : généralisation à des produits marchands non démontrée.
- Pas d’images sources reliées aux IDs : pas d’upload image ni de vignettes. Recherche par embeddings uniquement, aucune extraction CLIP locale revendiquée.
- Pas de ground truth de pertinence visuelle ni de protocole manuel complété. Aucune métrique de classement inventée.
- Les features CTR résument des similarités à un historique peu couvert. Leurs résultats ne prouvent pas l’inutilité des modalités.
- Provenance des agrégats de popularité inconnue : exclus. Provenance complète des poids des embeddings et licences des données non auditée.
- Le sous-échantillonnage uniforme des contenus n’assure pas les proportions exactes de clic. Les taux par split sont enregistrés.
- Pic mémoire non mesuré. Durée du run final : environ 68 secondes sur cette machine ; aucune promesse pour une autre machine.
- Le baseline constant ne personnalise pas. La démo expose un événement sauvegardé, pas un endpoint CTR arbitraire en production.
- Pas de fine-tuning, Roboflow, Streamlit ni publication GitHub. Ces étapes restent secondaires ou conditionnelles.
- Les sources et vecteurs lourds restent locaux, ignorés par Git et exclus de l’archive de livraison. Il faut relancer le pipeline avec les sources locales après extraction de cette archive.

## Prochaine action unique

Définir un nouveau benchmark à test fermé, puis élargir les vecteurs disponibles pour les historiques sans augmenter le catalogue cible, et mesurer sur validation si cette meilleure couverture améliore les similarités CTR. Ne pas réoptimiser sur le test déjà ouvert. Obtenir ensuite des images autorisées reliées aux IDs pour achever la validation visuelle.


## Reprise pédagogique : six notebooks exécutés

À la demande d’Ibrahim, le parcours principal est désormais en `.ipynb`, avec une explication française avant chaque cellule de code, des variables explicites et des calculs visibles.
Les six nouveaux notebooks sont dans `notebooks/`, avec une copie dans `outputs/notebooks/` et un guide dans `docs/LECTURE_NOTEBOOKS.md`.
Ils ont été exécutés dans une zone de préparation avec les sources réelles, avant installation dans ce projet. Les intermédiaires de préparation ne sont pas copiés : relancer 01 puis 02 pour les recréer ici.
Les anciens scripts `.py` et l’ancien notebook `01_demo.ipynb` sont conservés ; ils ne constituent plus le parcours de lecture recommandé et n’ont pas été réécrits.

Preuves : `reports/verification/notebook_rewrite.json` et `.log`. Six notebooks exécutés sans erreur ; splits strictement identiques à la référence ; 14 lignes de métriques CTR égales à la tolérance 1e-10 ; décision de sélection identique ; 12 listes de voisins avec mêmes identifiants et ordre, scores égaux à la tolérance 1e-7.
Les nouveaux résultats se trouvent dans `reports/notebook_metrics/`, les figures dans `reports/notebook_figures/` et les futurs intermédiaires dans `data/processed/notebooks/`.
Aucune donnée, aucun modèle ou hyperparamètre n’a été modifié pour améliorer les performances. Les limites du MVP initial demeurent.

## Mise à jour du 28 novembre 2026 : couverture historique étendue

Ce qui vient d'être fait, avec preuves :

- Le point faible identifié (couverture historique 4,3 %) est corrigé : les vecteurs BERT/CLIP des 91 717 items sources sont chargés par lots (`load_full_vectors` dans `src/data.py`, option `full_history_vectors` dans la config) et utilisés pour représenter l'historique. Le contenu proposé reste décrit par le sous-catalogue de 4 000 items. Aucun label n'intervient.
- Côté notebooks, nouvelle section dans `notebooks/02_feature_engineering.ipynb` (lecture par lots du parquet source, positions élargies), fonction `summarize_similarity(history_vectors, candidate_vector)` simplifiée. Notebooks 01, 02, 05 et 06 réexécutés sans erreur : `reports/verification/notebook_execution_2026.json`.
- Couverture mesurée : 1,0 sur les trois splits (`reports/notebook_metrics/history_audit.csv`, contre 0,043-0,045 avant).
- Résultats validation : `logistic_image` retenu, Log Loss 0,453016 contre 0,454745 pour le taux moyen, AUC 0,5587 contre 0,500. La fusion et l'ensemble restent inférieurs sur validation et sont rejetés. Preuves : `reports/notebook_metrics/validation_metrics.csv`, `selection.json`.
- Résultat test (lecture seule, test déjà ouvert) : AUC 0,487 pour `logistic_image`, le gain de validation ne se confirme PAS sur le test aux contenus inédits. Conclusion honnête à défendre : le signal image aide sur la fenêtre de validation mais ne généralise pas à des contenus jamais vus dans ce protocole.
- Ablation couverture 4,3 % contre 100 % : `reports/metrics/ablation_coverage.csv` (référence archivée dans `reports/metrics/run_coverage_limited/`). Le run `src` avec la nouvelle config a aussi été exécuté (273 s, métriques identiques à tolérance d'affichage).
- La démonstration de bout en bout est maintenant personnalisée : score 0,2777 pour l'événement exemple contre 0,1951 constant avant (`reports/notebook_metrics/end_to_end_demo.json`).
- Fichiers modifiés : `src/data.py`, `src/features.py`, `src/run.py`, `configs/baseline.json` (+ drapeau), `configs/multimodal_full.json` (nouveau), notebooks 02, 05, 06, `reports/metrics/ablation_coverage.csv`, intermédiaires `data/processed/notebooks/` (dont `full_item_vectors.npz`, environ 650 Mo, ignoré par Git).

Ce qui reste : application Streamlit, mise à jour README/docs/MODEL_CARD avec les nouveaux chiffres, tests pytest, init git et commits locaux. Publication GitHub non autorisée à ce stade.

Prochaine action unique : écrire `app/streamlit_app.py` et vérifier qu'il démarre.

## Fin de session : démonstration Streamlit et dépôt Git

- `app/streamlit_app.py` écrit et vérifié : serveur démarré (HTTP 200, health OK), chargement des données et de la prédiction validés hors navigateur. Le score interactif est personnalisé (0,162 avec 2 contenus d'historique, 0,258 avec 10, 0,049 sans historique pour le même contenu proposé). Un premier défaut a été trouvé et corrigé grâce à cette vérification : le modèle retenu (`logistic_image`) n'attend que ses 3 colonnes.
- Dépôt Git initialisé (branche `main`), deux commits locaux : socle du projet, puis couverture étendue + Streamlit. Aucun fichier lourd (parquet, npz, joblib) ni secret tracké ; `data/processed/` et `work/` restent ignorés. La publication GitHub reste à faire : elle nécessite un dépôt distant et l'accord d'Ibrahim.
- Documentation mise à jour avec les nouveaux chiffres : README, MODEL_CARD, DECISIONS (D11, D12). Tests pytest : 6 réussis. Copies des notebooks dans `outputs/notebooks/`.
- Une capture d'écran réelle de l'app n'a pas pu être prise automatiquement (panneau navigateur indisponible dans la session) : ouvrir http://localhost:8517 (serveur lancé) et capturer manuellement pour le README.

Prochaine action unique : créer le dépôt distant GitHub, y pousser la branche `main`, puis compléter l'évaluation manuelle des voisins (protocole 0/1/2) dès que des images autorisées sont disponibles.

## Publication GitHub

Dépôt publié : https://github.com/IM003/multimodal-product-intelligence (branche main, commits e7ec17c et précédents, poussé et vérifié par ls-remote). Reste à faire par Ibrahim : captures d'écran de l'app Streamlit ajoutées au README, puis passage du dépôt en Public.
