# Décisions

- D01 : conserver les données sources à leur emplacement, lecture seule. Sous-catalogue fixé par graine 42 ; aucun dataset lourd copié.
- D02 : utiliser MicroLens x2. Le dépôt officiel signale une fuite de labels de x1 : https://github.com/reczoo/WWW2025_MMCTR_Challenge . Les caractéristiques locales correspondent à x2, sans certification indépendante de provenance.
- D03 : les items sont des contenus vidéo. Le nom de travail reste provisoire ; aucune revendication de validation sur le commerce électronique.
- D04 : employer les embeddings BERT/CLIP fournis. Aucune extraction locale ou fine-tuning revendiqué. Provenance exacte des poids et normalisation d’origine non auditée.
- D05 : reconstruire un benchmark local à partir du train officiel uniquement. Frontières temporelles strictes et identifiants de contenus disjoints entre train, validation et test. Évaluer la généralisation à de nouveaux contenus ; ce protocole n’est pas comparable au leaderboard.
- D06 : exclure likes_level et views_level du CTR principal car la date de calcul de ces agrégats est inconnue. Exclure identifiants bruts, timestamp absolu et embeddings PCA fournis. Ne calculer aucune statistique de clic utilisant validation ou test.
- D07 : historiques filtrés avant chaque exposition, cible retirée. Le sous-catalogue réduit la couverture historique : la mesurer.
- D08 : validation pour comparer les modèles et retenir éventuellement une moyenne de probabilités. Test final évalué une fois après ce choix ; aucune recherche ultérieure fondée sur le test.
- D09 : sans images sources ni jugements de pertinence, pas de métrique de pertinence visuelle revendiquée. Les voisins, distances et recouvrements de tags servent seulement à une revue qualitative reproductible.
- D10 : interface secondaire. Livrer une démonstration notebook et un rapport HTML locaux après vérification du pipeline. Aucun envoi, déploiement ni publication.
- D11 : couverture historique étendue. Les similarités candidat/historique utilisent les vecteurs BERT/CLIP des 91 717 items sources, chargés par lots, sans aucun label. Le contenu proposé reste décrit par le sous-catalogue. La décision de retenir `logistic_image` est prise sur validation ; le test, déjà ouvert, n'est lu qu'une fois et ne confirme pas le gain. L'ablation est enregistrée dans `reports/metrics/ablation_coverage.csv`.
- D12 : démonstration Streamlit locale lisant uniquement les fichiers produits par les notebooks. Score de clic interactif construit sur un historique fictif avec les mêmes définitions de features que le notebook 02. Pas de déploiement.
