# Données

Les sources restent hors dépôt. Source officielle : https://github.com/reczoo/WWW2025_MMCTR_Challenge . Passer `--source-root CHEMIN` pour changer la racine locale. Le script attend `item_raw_feature.parquet` et le chemin d’interactions défini dans configs/baseline.json.

Le code du dépôt officiel est sous Apache 2.0 ; cela ne démontre pas une licence identique pour les vidéos, images ou données. Vérifier les conditions du dataset avant redistribution. Aucun média source redistribué ici.

`processed/` contient vecteurs, modèles et manifestes locaux, ignorés par Git. La lecture du fichier brut de 619 Mo se fait par lots ; plusieurs centaines de Mo de mémoire restent nécessaires pour les interactions filtrées. Pic mémoire non mesuré. Environ 1 Go de sources déjà présentes est nécessaire ; rien n’a été téléchargé.
