# Fiche modèle

Modèle retenu : `logistic_image`, critère : Log Loss de validation. Usage : prototype pédagogique de prédiction de clic, pas une décision commerciale.

Le catalogue réel contient des vidéos MicroLens. Les images brutes ne sont pas disponibles dans les ressources reliées aux identifiants : le module visuel interroge les embeddings CLIP RN50 déjà fournis. L’extraction locale, la recherche par nouvelle image et les vignettes ne sont pas validées. Les titres et tags sont disponibles. Aucun résultat de ce benchmark ne prouve une performance sur des produits marchands.

Sous-catalogue uniforme de 4 000 contenus, graine 42, sans stratification par label. Toutes les interactions du train officiel ciblant ce catalogue sont lues par lots. Après déduplication des triplets utilisateur/contenu/date, les quantiles temporels 70 % et 85 % fixent les frontières. Une permutation indépendante des contenus répartit les groupes 70/15/15 : seules les interactions compatibles avec le groupe ET la fenêtre temporelle sont conservées. Les interactions écartées et les taux de clic sont audités. Ce protocole exigeant mesure de nouveaux contenus dans le futur. Les utilisateurs peuvent apparaître dans plusieurs splits. Les historiques fournis sont filtrés strictement avant l’exposition et la cible en est retirée. Les embeddings de contenus futurs peuvent exister comme métadonnées sans labels ; leur présence dans un historique antérieur n’est pas une utilisation du label futur. Aucun scaler CTR n’est ajusté hors train.

Le CTR tabulaire utilise le nombre de tags, la longueur du titre, le logarithme de la longueur d'historique et un indicateur de couverture. Les variantes image et texte utilisent chacune trois similarités candidat/historique : cosinus au profil moyen normalisé, maximum et moyenne. La fusion concatène ces dix features. Les similarités d'historique s'appuient sur les vecteurs des 91 717 items sources (couverture 100 %, contre 4,3 % dans la première version) ; le contenu proposé reste décrit par le sous-catalogue. L'historique est limité aux vingt derniers événements valides. likes_level et views_level sont exclus à cause de leur provenance temporelle inconnue. Aucun taux de clic par utilisateur ou contenu n'est créé.

Avec la couverture étendue, la régression logistique image améliore la Log Loss de validation (0,4530 contre 0,4547 pour le taux moyen, AUC 0,559 contre 0,500) et est retenue. Ce gain ne se confirme pas sur le test (AUC 0,487) aux contenus inédits. La fusion et l'ensemble ne démontrent pas de gain supplémentaire et sont rejetés. L'ablation de couverture est dans `reports/metrics/ablation_coverage.csv`. La PR est rapportée par Average Precision (AP), pas par aire trapézoïdale. Aucun intervalle de confiance n'a été calculé, et de petits écarts ne doivent pas être surinterprétés.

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

Limites : échantillonnage des expositions du challenge non audité ; les probabilités ne sont pas validées comme CTR réel d’une plateforme. Les poids des embeddings fournis, les licences des médias et leur provenance exacte ne sont pas certifiés ici. Aucune donnée personnelle additionnelle collectée. Aucun déploiement.

La première exécution a révélé un défaut du sélecteur qui excluait le taux moyen des candidats. Le défaut a été corrigé en l’incluant selon la même Log Loss de validation. Le pipeline a été réexécuté à données et hyperparamètres identiques ; aucune optimisation sur le test n’a suivi. Pour les futures expériences, réserver un nouveau test fermé avant tout développement guidé par ces résultats.
