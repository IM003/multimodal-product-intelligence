"""Construire les documents à partir des seuls artefacts réellement produits."""
import html
import json
import shutil
from pathlib import Path
import nbformat as nbf
import pandas as pd

from .demo import example


def read_json(name):
    return json.loads(Path(f'reports/metrics/{name}.json').read_text(encoding='utf-8'))


def main():
    metrics = pd.read_csv('reports/metrics/ctr_metrics.csv')
    audit = read_json('data_audit')
    metadata = read_json('run_metadata')
    selected = read_json('selection')
    demo = example()
    Path('outputs').mkdir(exist_ok=True)
    Path('docs').mkdir(exist_ok=True)
    Path('reports/metrics/end_to_end_demo.json').write_text(json.dumps(demo,ensure_ascii=False,indent=2),encoding='utf-8')
    table = metrics.round(6).to_markdown(index=False)
    description = '''Le catalogue réel contient des vidéos MicroLens. Les images brutes ne sont pas disponibles dans les ressources reliées aux identifiants : le module visuel interroge les embeddings CLIP RN50 déjà fournis. L’extraction locale, la recherche par nouvelle image et les vignettes ne sont pas validées. Les titres et tags sont disponibles. Aucun résultat de ce benchmark ne prouve une performance sur des produits marchands.'''
    methodology = '''Sous-catalogue uniforme de 4 000 contenus, graine 42, sans stratification par label. Toutes les interactions du train officiel ciblant ce catalogue sont lues par lots. Après déduplication des triplets utilisateur/contenu/date, les quantiles temporels 70 % et 85 % fixent les frontières. Une permutation indépendante des contenus répartit les groupes 70/15/15 : seules les interactions compatibles avec le groupe ET la fenêtre temporelle sont conservées. Les interactions écartées et les taux de clic sont audités. Ce protocole exigeant mesure de nouveaux contenus dans le futur. Les utilisateurs peuvent apparaître dans plusieurs splits. Les historiques fournis sont filtrés strictement avant l’exposition et la cible en est retirée. Les embeddings de contenus futurs peuvent exister comme métadonnées sans labels ; leur présence dans un historique antérieur n’est pas une utilisation du label futur. Aucun scaler CTR n’est ajusté hors train.'''
    features = '''Le CTR tabulaire utilise le nombre de tags, la longueur du titre, le logarithme de la longueur d’historique et un indicateur de couverture. Les variantes image et texte utilisent chacune trois similarités candidat/historique : cosinus au profil moyen normalisé, maximum et moyenne. La fusion concatène ces dix features. Les variantes image/texte mesurent donc ces résumés de similarité et non toute la capacité des embeddings. L’historique est limité aux vingt derniers événements valides et aux vecteurs connus du sous-catalogue. likes_level et views_level sont exclus à cause de leur provenance temporelle inconnue. Aucun taux de clic par utilisateur ou contenu n’est créé.'''
    retrieval = '''KNN exact avec distance cosinus, vecteurs normalisés et retrait de la requête. Comparaison : tags seuls, CLIP seul, TF-IDF des titres seul, et concaténation normalisée tags/CLIP/BERT à poids égaux. La démonstration rapide utilise une fusion CLIP/BERT à poids égaux, distincte de l’ablation à trois modalités. K=5 fixe la taille de présentation, sans prétention d’optimalité. L’index est construit sur le catalogue complet connu ; le vocabulaire TF-IDF n’intervient pas dans le CTR. Aucune Precision@K, Recall@K ou NDCG n’est annoncée : les tags ne constituent pas des jugements indépendants de pertinence et les négatifs du challenge ne sont pas des jugements exhaustifs du catalogue.'''
    findings = '''Sur ce protocole, aucun modèle entraîné ne dépasse le taux moyen en Log Loss de validation. La fusion et le boosting ne démontrent aucun gain. La PR est rapportée par Average Precision (AP), pas par aire trapézoïdale ; le taux de clic donne son repère naïf. Les AUC sont proches du hasard. Les profils sont peu couverts par le sous-catalogue et les résumés de similarité peuvent perdre beaucoup d’information. Le modèle constant ne personnalise pas : conserver cette limite dans toute présentation. Aucun intervalle de confiance n’a été calculé, et de petits écarts ne doivent pas être surinterprétés.'''
    error_analysis = '''Les fichiers error_examples.csv et segments.json exposent les négatifs les plus scorés, les positifs les moins scorés et la qualité selon la couverture historique. Avec le modèle constant retenu, ces scores sont ex æquo et ne forment pas une explication causale des erreurs. Pour la recherche, vérifier manuellement les trois requêtes fixes dans retrieval_examples.json : noter 0 (hors sujet), 1 (thème proche), 2 (fortement similaire), séparément pour le titre et, lorsque disponibles, les images. Sans vignettes, seule la cohérence textuelle peut être examinée ; la pertinence visuelle reste non validée. Priorité suivante : élargir la couverture des vecteurs historiques et mesurer l’apport sur validation dans un nouveau protocole à test encore fermé.'''
    Path('docs/DATA_DICTIONARY.md').write_text(f'''# Dictionnaire des données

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

{methodology}

{features}

Audit mesuré : `reports/metrics/data_audit.json`. Taille et empreinte du pied Parquet permettent une identification rapide, sans remplacer un hash complet des sources. Les doublons comptés portent sur le sous-ensemble, pas sur toutes les interactions source.
''',encoding='utf-8')
    Path('docs/MODEL_CARD.md').write_text(f'''# Fiche modèle

Modèle retenu : `{selected['selected']}`, critère : Log Loss de validation. Usage : prototype pédagogique de prédiction de clic, pas une décision commerciale.

{description}

{methodology}

{features}

{findings}

{table}

Limites : échantillonnage des expositions du challenge non audité ; les probabilités ne sont pas validées comme CTR réel d’une plateforme. Les poids des embeddings fournis, les licences des médias et leur provenance exacte ne sont pas certifiés ici. Aucune donnée personnelle additionnelle collectée. Aucun déploiement.

La première exécution a révélé un défaut du sélecteur qui excluait le taux moyen des candidats. Le défaut a été corrigé en l’incluant selon la même Log Loss de validation. Le pipeline a été réexécuté à données et hyperparamètres identiques ; aucune optimisation sur le test n’a suivi. Pour les futures expériences, réserver un nouveau test fermé avant tout développement guidé par ces résultats.
''',encoding='utf-8')
    Path('docs/INTERVIEW_NOTES.md').write_text(f'''# Notes d’entretien

- Problème : rechercher des contenus proches et estimer le clic sur le même catalogue multimodal.
- Réutilisation technique : vecteurs normalisés et KNN pour les voisins ; profils d’historique pour relier le candidat à l’utilisateur ; baselines comparables pour le CTR.
- Preuve de rigueur : contenus disjoints, dates strictes, historiques filtrés, test exclu de la sélection.
- Résultat : le taux moyen est meilleur sur la métrique de sélection. Le prototype ne démontre pas encore de valeur prédictive multimodale.
- Limite centrale : données vidéo, pas catalogue commercial ; embeddings fournis et images sources absentes.
- Descente de gradient : les modèles logistiques minimisent une perte ; l’optimisation est confiée à scikit-learn, sans optimiseur réimplémenté.
- Ensemble : moyenne à poids égaux des deux candidats complémentaires, rejetée selon validation.
- Fine-tuning/Roboflow : différés, aucune annotation utile ou comparaison avant/après disponible.
- Prochaine expérience : mieux couvrir les historiques, avec budget et protocole fixés avant de regarder un nouveau test.

Ne pas annoncer une amélioration, une extraction CLIP locale, une validation visuelle ou un déploiement qui n’ont pas été obtenus.
''',encoding='utf-8')
    Path('data/README.md').write_text('''# Données

Les sources restent hors dépôt. Source officielle : https://github.com/reczoo/WWW2025_MMCTR_Challenge . Passer `--source-root CHEMIN` pour changer la racine locale. Le script attend `item_raw_feature.parquet` et le chemin d’interactions défini dans configs/baseline.json.

Le code du dépôt officiel est sous Apache 2.0 ; cela ne démontre pas une licence identique pour les vidéos, images ou données. Vérifier les conditions du dataset avant redistribution. Aucun média source redistribué ici.

`processed/` contient vecteurs, modèles et manifestes locaux, ignorés par Git. La lecture du fichier brut de 619 Mo se fait par lots ; plusieurs centaines de Mo de mémoire restent nécessaires pour les interactions filtrées. Pic mémoire non mesuré. Environ 1 Go de sources déjà présentes est nécessaire ; rien n’a été téléchargé.
''',encoding='utf-8')
    readme = f'''# Multimodal Product Intelligence System

Prototype de recherche multimodale, recommandation par contenu et prédiction de clic sur un catalogue commun. Le MVP repose sur des contenus vidéo MicroLens et prépare une adaptation à un catalogue de produits.

## Aperçu réel

![Courbes CTR générées](reports/figures/ctr_curves.png)

## Fonctionnalités et état

- Recherche visuelle sur embeddings CLIP fournis et recommandations KNN reproductibles.
- Comparaison tags, image, TF-IDF et fusion multimodale ; exemples sauvegardés.
- Baseline de taux moyen, régressions logistiques, boosting tabulaire, ablations et ensemble évalués.
- Démonstration d’un même contenu : voisins et probabilité de clic d’un événement sauvegardé.
- Images brutes, chargement d’une nouvelle image et pertinence visuelle : non validés.

## Architecture

Parquet source → audit et sous-catalogue → split temporel par contenus → features historiques et multimodales → CTR et évaluation. Le même sous-catalogue alimente les index KNN et la démonstration.

La logique est dans `src/`, le notebook sert de présentation. Aucun service externe nécessaire à l’exécution locale.

## Données et méthodologie

{description}

{methodology}

{features}

Source : [dépôt officiel du challenge](https://github.com/reczoo/WWW2025_MMCTR_Challenge). Version x2 ; le dépôt signale une fuite dans x1. Les conditions de redistribution des données et médias doivent être vérifiées séparément de la licence du code officiel. Voir `data/README.md` et `docs/DATA_DICTIONARY.md`.

## Modèles et résultats vérifiés

{table}

{findings}

{retrieval}

## Analyse des erreurs

{error_analysis}

## Installation et exécution

Python {metadata['python']} utilisé. Un environnement Python 3.12 ou ultérieur avec des roues compatibles convient ; les versions effectivement exécutées sont consignées dans `reports/metrics/run_metadata.json` et `requirements-lock.txt`.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements-lock.txt
python -m src.run --config configs/baseline.json --source-root "CHEMIN/compet"
python -m pytest tests -q
python -m src.demo
python -m src.report
```

Sur la machine actuelle, utiliser `& C:/Users/imans/anaconda3/python.exe` à la place de `python`. `configs/baseline.json` contient déjà le chemin local inspecté. `python -m src.demo --item-id ID --k 5` permet une autre requête du sous-catalogue ; le score CTR sauvegardé n’existe que pour l’exemple par défaut.

## Structure

- `configs/baseline.json` : graine, taille, sources et K.
- `src/data.py`, `features.py` : chargement, split et features.
- `src/run.py` : modèles, ablations, métriques et preuves.
- `src/retrieval.py`, `demo.py` : KNN et exemple complet.
- `notebooks/01_demo.ipynb` : présentation reproductible après exécution du pipeline.
- `reports/metrics/`, `reports/figures/` : résultats réels.
- `docs/` : inventaire, décisions, dictionnaire et fiche modèle.
- `tests/` : fuite temporelle, contenus disjoints, historique et voisins.

## Limites et suite

La recherche retourne des voisins mais sa pertinence visuelle reste à valider sur les médias réels. Aucun gain CTR démontré. Pas d’intervalle de confiance ni de comparaison au leaderboard. Le test local est désormais ouvert : prévoir un nouveau test pour les prochaines expériences. Le pic mémoire n’est pas mesuré. La démonstration sauvegardée ne constitue pas un service CTR en ligne.

Priorités : couverture complète des historiques, nouveau protocole fermé, évaluation manuelle des voisins avec images autorisées, puis modèle multimodal plus riche si les baselines le justifient. Fine-tuning et Roboflow restent conditionnels. Interface Streamlit et publication GitHub non réalisées.

## Auteur

Ibrahim MOUSSA MANSOUR, étudiant en Master Web Intelligence et Science des Données, en double diplôme avec l’Institut Galilée de l’Université Sorbonne Paris Nord. Projet de démonstration Data et IA.
'''
    Path('README.md').write_text(readme,encoding='utf-8')
    # Verrouiller les dépendances transitives effectivement présentes, sans figer tout Anaconda.
    import importlib.metadata as md
    packages = ['numpy','pandas','pyarrow','scipy','scikit-learn','matplotlib','joblib','threadpoolctl',
                'pytest','nbformat','nbclient','ipykernel']
    Path('requirements-lock.txt').write_text('\n'.join(f'{p}=={md.version(p)}' for p in packages)+'\n',encoding='utf-8')
    document = f'''<!doctype html><html lang="fr"><meta charset="utf-8"><title>Résultats du prototype multimodal</title>
<style>body{{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px;color:#172333}}h1,h2{{color:#153c57}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid #ccd6de;text-align:left;padding:8px}}pre{{white-space:pre-wrap;background:#f2f5f8;padding:20px}}img{{max-width:100%}}.state{{padding:20px;background:#fff3cd}}</style>
<h1>Recherche et prédiction de clic multimodales</h1><p class="state">Pipeline exécuté. Aucun gain CTR démontré face au taux moyen. Recherche sur embeddings fonctionnelle ; pertinence visuelle non validée.</p>
<h2>Données réelles</h2><p>{html.escape(description)}</p><pre>{html.escape(json.dumps(audit['splits'],indent=2))}</pre>
<h2>Résultats mesurés</h2>{metrics.round(6).to_html(index=False)}<p>{html.escape(findings)}</p><img src="ctr_curves.png" alt="Courbes ROC et précision rappel réelles">
<h2>Un exemple complet</h2><pre>{html.escape(json.dumps(demo,ensure_ascii=False,indent=2))}</pre>
<h2>Interprétation et limites</h2><p>{html.escape(error_analysis)}</p><p>{html.escape(retrieval)}</p>
<h2>Reproduction</h2><pre>python -m src.run --config configs/baseline.json\npython -m pytest tests -q\npython -m src.demo\npython -m src.report</pre></html>'''
    Path('outputs/rapport_mvp.html').write_text(document,encoding='utf-8')
    shutil.copyfile('reports/figures/ctr_curves.png','outputs/ctr_curves.png')
    shutil.copyfile('README.md','outputs/README.md')
    book = nbf.v4.new_notebook()
    book.cells = [nbf.v4.new_markdown_cell('# Démonstration multimodale\n\nExécuter le pipeline depuis la racine avant ce notebook. Données réelles MicroLens ; embeddings fournis. Aucun gain CTR revendiqué.'),
                  nbf.v4.new_code_cell("from pathlib import Path\nimport os, sys\nif Path.cwd().name == 'notebooks':\n    os.chdir('..')\nsys.path.insert(0, str(Path.cwd()))\nimport pandas as pd\nfrom src.demo import example\npd.read_csv('reports/metrics/ctr_metrics.csv')"),
                  nbf.v4.new_code_cell("result = example()\nresult"),
                  nbf.v4.new_code_cell("from IPython.display import Image, display\ndisplay(Image('reports/figures/ctr_curves.png'))"),
                  nbf.v4.new_markdown_cell('## Limites\n\nLa probabilité retenue est le taux moyen du train. Les voisins utilisent les embeddings fournis ; sans images, leur pertinence visuelle reste à vérifier. Le test local est ouvert, aucune nouvelle optimisation ne doit s’appuyer sur ses scores.')]
    book.metadata['kernelspec'] = {'display_name':'Python 3','language':'python','name':'python3'}
    nbf.write(book,'notebooks/01_demo.ipynb')
    print('Rapport HTML, README, dictionnaire, fiche modèle et notebook générés.')


if __name__ == '__main__':
    main()
