"""Démonstration Streamlit du système multimodal.

Lancer depuis la racine du projet :
    streamlit run app/streamlit_app.py

L'application lit uniquement les fichiers produits par le pipeline :
aucun modèle n'est réentraîné ici. Les données sont des contenus vidéo
MicroLens ; les images sources ne sont pas disponibles, seuls les
embeddings fournis par le challenge sont utilisés.
"""
from pathlib import Path
import ast
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

st.set_page_config(page_title="Multimodal Product Intelligence", layout="wide")

project_root = Path(__file__).resolve().parent.parent
processed_dir = project_root / "data" / "processed" / "notebooks"
metrics_dir = project_root / "reports" / "notebook_metrics"
figures_dir = project_root / "reports" / "notebook_figures"


@st.cache_data(show_spinner=False)
def load_catalog():
    catalog = pd.read_parquet(processed_dir / "catalog.parquet")
    catalog["item_id"] = catalog["item_id"].astype(int)
    return catalog.set_index("item_id")


@st.cache_resource(show_spinner="Chargement des vecteurs du catalogue")
def load_catalog_vectors():
    with np.load(processed_dir / "catalog_vectors.npz") as stored:
        return stored["item_ids"], stored["image"], stored["text"]


@st.cache_resource(show_spinner="Chargement des vecteurs de tous les items")
def load_full_vectors():
    with np.load(processed_dir / "full_item_vectors.npz") as stored:
        full_positions = {int(item): position
                          for position, item in enumerate(stored["item_ids"])}
        return full_positions, stored["image"], stored["text"]


@st.cache_resource(show_spinner=False)
def load_models():
    return joblib.load(processed_dir / "ctr_models.joblib")


def count_tags(tags_value):
    """Compter les tags d'une ligne du catalogue (liste numpy ou texte CSV)."""
    if isinstance(tags_value, (list, tuple, np.ndarray)):
        return float(len(tags_value))
    try:
        return float(len(ast.literal_eval(str(tags_value))))
    except (ValueError, SyntaxError):
        return 0.0


def show_neighbors(query_id, representation_name, vectors, item_ids, k=5):
    """Calculer et afficher les voisins cosinus d'un contenu, requête exclue."""
    normalized_vectors = normalize(vectors)
    query_position = int(np.flatnonzero(item_ids == query_id)[0])

    neighbor_index = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=1)
    neighbor_index.fit(normalized_vectors)
    distances, positions = neighbor_index.kneighbors(
        normalized_vectors[query_position:query_position + 1], n_neighbors=k + 1
    )

    neighbor_rows = []
    for distance, position in zip(distances[0], positions[0]):
        neighbor_id = int(item_ids[position])
        if neighbor_id == query_id:
            continue
        neighbor_rows.append({
            "item_id": neighbor_id,
            "cosine": float(np.clip(1 - distance, -1, 1)),
            "titre": str(catalog.loc[neighbor_id, "item_title"]),
        })
    st.dataframe(pd.DataFrame(neighbor_rows), use_container_width=True)


def predict_click_probability(history_ids, target_id):
    """Reconstruire les mêmes features que le notebook 02, puis prédire."""
    full_positions, full_image, full_text = load_full_vectors()
    _, image_vectors, text_vectors = load_catalog_vectors()
    model_bundle = load_models()

    candidate_position = int(np.flatnonzero(item_ids == target_id)[0])
    history_positions = [full_positions[int(item)] for item in history_ids
                         if int(item) in full_positions]

    # Ordre strictement identique au notebook 02.
    tabular = [count_tags(catalog.loc[target_id, "item_tags"]),
               float(len(str(catalog.loc[target_id, "item_title"]))),
               float(np.log1p(len(history_ids))),
               float(len(history_positions) > 0)]

    similarity_rows = []
    for full_matrix, catalog_matrix in [(full_image, image_vectors),
                                        (full_text, text_vectors)]:
        if len(history_positions) == 0:
            similarity_rows.append([0.0, 0.0, 0.0])
            continue
        history_vectors = full_matrix[history_positions]
        candidate_vector = catalog_matrix[candidate_position]
        mean_profile = normalize(history_vectors.mean(axis=0, keepdims=True))[0]
        cosines = history_vectors @ candidate_vector
        similarity_rows.append([float(mean_profile @ candidate_vector),
                                float(cosines.max()), float(cosines.mean())])

    features = np.asarray([tabular + similarity_rows[0] + similarity_rows[1]])
    model_name = model_bundle["selection"]["selected"]
    model = model_bundle["models"][model_name]
    # Chaque modèle n'utilise que ses colonnes : tabulaire 0-3, image 4-6, texte 7-9.
    feature_mode = model_bundle["feature_modes"][model_name]
    column_slices = {
        "tabular": features[:, 0:4],
        "image": features[:, 4:7],
        "text": features[:, 7:10],
        "multimodal": features,
    }
    probability = float(model.predict_proba(column_slices[feature_mode])[0, 1])
    return model_name, probability


catalog = load_catalog()
item_ids, image_vectors, text_vectors = load_catalog_vectors()

st.title("Multimodal Product Intelligence")
st.caption("Recherche de contenus similaires, recommandation et score de clic. "
           "Données MicroLens (vidéos), embeddings fournis par le challenge WWW2025 MMCTR.")

tab_search, tab_ctr, tab_metrics, tab_limits = st.tabs(
    ["Produits similaires", "Score de clic", "Métriques", "Limites"]
)

# ------------------------------------------------------------------ recherche
with tab_search:
    st.markdown(
        "Choisissez un contenu et une représentation. Les voisins sont calculés "
        "par similarité cosinus, la requête étant exclue des résultats."
    )
    representation = st.radio(
        "Représentation",
        ["Image (CLIP)", "Texte (BERT)", "Fusion image + texte"],
        horizontal=True,
    )
    choice = st.selectbox(
        "Contenu de la requête",
        catalog.index,
        format_func=lambda item_id: f"{item_id} - {str(catalog.loc[item_id, 'item_title'])[:70]}",
    )
    k = st.slider("Nombre de voisins", 3, 10, 5)
    if representation == "Image (CLIP)":
        vectors = image_vectors
    elif representation == "Texte (BERT)":
        vectors = text_vectors
    else:
        vectors = np.column_stack([image_vectors, text_vectors])
    show_neighbors(int(choice), representation, vectors, item_ids, k)
    st.info("Les images sources ne sont pas disponibles : les voisins sont identifiés "
            "par titre. Aucune validation visuelle n'est revendiquée.", icon="ℹ️")

# ------------------------------------------------------------------ score CTR
with tab_ctr:
    st.markdown(
        "Construisez un historique fictif (les contenus déjà consultés) puis un contenu "
        "proposé. Les features sont recalculées avec la même définition que le notebook 02, "
        "et le modèle retenu sur validation prédit la probabilité de clic."
    )
    left_column, right_column = st.columns(2)
    with left_column:
        history_ids = st.multiselect(
            "Historique de l'utilisateur (1 à 20 contenus)",
            catalog.index,
            format_func=lambda item_id: f"{item_id} - {str(catalog.loc[item_id, 'item_title'])[:60]}",
        )
        history_ids = history_ids[-20:]
    with right_column:
        target_id = st.selectbox(
            "Contenu proposé",
            catalog.index,
            index=1,
            format_func=lambda item_id: f"{item_id} - {str(catalog.loc[item_id, 'item_title'])[:70]}",
        )

    if st.button("Prédire la probabilité de clic", type="primary"):
        if len(history_ids) == 0:
            st.warning("Choisissez au moins un contenu dans l'historique.", icon="⚠️")
        else:
            model_name, probability = predict_click_probability(history_ids, int(target_id))
            st.metric("Probabilité de clic prédite", f"{probability:.4f}")
            st.caption(f"Modèle : {model_name} (choisi sur validation, jamais sur le test). "
                       "Ce score est une démonstration, pas un système de production.")

# ------------------------------------------------------------------ métriques
with tab_metrics:
    st.markdown("Comparaison des modèles sur les mêmes splits, sélection par Log Loss de validation.")
    metrics_table = pd.read_csv(metrics_dir / "ctr_metrics.csv")
    st.dataframe(metrics_table, use_container_width=True)
    selection = json.loads((metrics_dir / "selection.json").read_text(encoding="utf-8"))
    st.json(selection)
    curves_path = figures_dir / "ctr_curves.png"
    if curves_path.exists():
        st.image(str(curves_path), caption="Courbes ROC et précision-rappel sur le test local")
    ablation_path = project_root / "reports" / "metrics" / "ablation_coverage.csv"
    if ablation_path.exists():
        st.markdown("Ablation : effet de la couverture historique (4,3 % contre 100 %).")
        st.dataframe(pd.read_csv(ablation_path), use_container_width=True)

# -------------------------------------------------------------------- limites
with tab_limits:
    st.markdown(
        """
- Les données sont des vidéos MicroLens, pas un catalogue marchand : la généralisation aux produits e-commerce n'est pas démontrée.
- Les images sources ne sont pas disponibles : la recherche visuelle repose sur les embeddings CLIP fournis, sans vignettes ni validation visuelle.
- Le gain du modèle image est visible sur la validation (Log Loss 0,4530 contre 0,4547 pour le taux moyen) mais pas sur le test aux contenus inédits (AUC 0,487) : à signaler honnêtement.
- Les features CTR résument l'historique en quelques similarités ; elles n'exploitent pas toute l'information des embeddings.
- Le test local a déjà été ouvert : toute nouvelle expérience devra prévoir un nouveau test fermé.
        """
    )
