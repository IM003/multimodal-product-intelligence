# Dictionnaire des données

Unité : exposition d’un contenu à un utilisateur, avec cible binaire `label`.

| Champ | Type | Usage et limite |
|---|---|---|
| user_id | entier pseudonyme | Audit ; non utilisé comme feature |
| item_id | entier | Jointure et séparation des contenus ; zéro réservé au padding |
| timestamp | millisecondes Unix | Découpage ; non utilisé directement par le modèle |
| hist_seq / hist_seq_ts | listes alignées | Historique filtré strictement avant timestamp |
| label | 0/1 | Clic fourni par le challenge, pas une vente |
| item_title / item_title_cn | texte | Titre anglais disponible et titre chinois ; titre anglais utilisé |
| item_tags | liste d’identifiants | Métadonnée de contenu ; sémantique détaillée non fournie |
| img_emb_CLIPRN50 | 1024 float32 | Embedding image fourni, pas extrait localement |
| txt_emb_BERT | 768 float32 | Embedding texte fourni |
| likes_level / views_level | entier | Exclus du CTR, date de calcul inconnue |
| item_emb_d128 | 128 nombres | Non utilisé, réduction amont non auditée |

Sous-catalogue uniforme de 4 000 contenus, graine 42, sans stratification par label. Toutes les interactions du train officiel ciblant ce catalogue sont lues par lots. Après déduplication des triplets utilisateur/contenu/date, les quantiles temporels 70 % et 85 % fixent les frontières. Une permutation indépendante des contenus répartit les groupes 70/15/15 : seules les interactions compatibles avec le groupe ET la fenêtre temporelle sont conservées. Les interactions écartées et les taux de clic sont audités. Ce protocole exigeant mesure de nouveaux contenus dans le futur. Les utilisateurs peuvent apparaître dans plusieurs splits. Les historiques fournis sont filtrés strictement avant l’exposition et la cible en est retirée. Les embeddings de contenus futurs peuvent exister comme métadonnées sans labels ; leur présence dans un historique antérieur n’est pas une utilisation du label futur. Aucun scaler CTR n’est ajusté hors train.

Le CTR tabulaire utilise le nombre de tags, la longueur du titre, le logarithme de la longueur d’historique et un indicateur de couverture. Les variantes image et texte utilisent chacune trois similarités candidat/historique : cosinus au profil moyen normalisé, maximum et moyenne. La fusion concatène ces dix features. Les variantes image/texte mesurent donc ces résumés de similarité et non toute la capacité des embeddings. L’historique est limité aux vingt derniers événements valides et aux vecteurs connus du sous-catalogue. likes_level et views_level sont exclus à cause de leur provenance temporelle inconnue. Aucun taux de clic par utilisateur ou contenu n’est créé.

Audit mesuré : `reports/metrics/data_audit.json`. Taille et empreinte du pied Parquet permettent une identification rapide, sans remplacer un hash complet des sources. Les doublons comptés portent sur le sous-ensemble, pas sur toutes les interactions source.
