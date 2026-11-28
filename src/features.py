"""Descripteurs de contenu et adéquation avec un historique antérieur."""
import numpy as np
from sklearn.preprocessing import normalize


def build_features(frame, catalog, image, text, full=None):
    # full = (item_ids, image, text) normalisés pour TOUS les items sources.
    # Les similarités avec l'historique utilisent alors le catalogue étendu,
    # les items cibles restant dans le sous-catalogue.
    full_ids, full_image, full_text = (None, None, None) if full is None else full
    full_lookup = None if full_ids is None else {int(item): i for i, item in enumerate(full_ids)}
    lookup = {int(item): i for i,item in enumerate(catalog.item_id)}
    # Compte et longueur : sans statistiques de labels ou de popularité.
    content = np.array([[len(tags), len(str(title))] for tags,title in zip(catalog.item_tags,catalog.item_title)], dtype=np.float32)
    base, image_features, text_features = [], [], []
    bad_history, covered, possible, target_removed = 0, 0, 0, 0
    for row in frame.itertuples(index=False):
        pos = lookup[row.item_id]
        seq, times = np.asarray(row.hist_seq), np.asarray(row.hist_seq_ts)
        if len(seq) != len(times):
            raise ValueError('Historique et dates incompatibles')
        invalid = (seq > 0) & (times >= row.timestamp)
        bad_history += int(invalid.sum())
        keep = (seq > 0) & (times > 0) & (times < row.timestamp) & (seq != row.item_id)
        target_removed += int(((seq == row.item_id)&(seq > 0)).sum())
        history = seq[keep][-20:]
        if full_lookup is not None:
            hist_positions = [full_lookup[int(item)] for item in history if int(item) in full_lookup]
        else:
            hist_positions = [lookup[int(item)] for item in history if int(item) in lookup]
        covered += len(hist_positions)
        possible += len(history)
        base.append([*content[pos], np.log1p(len(history)), float(bool(hist_positions))])
        for vectors, output in [(image,image_features),(text,text_features)]:
            source = full_text if (full_lookup is not None and vectors is text) else \
                     full_image if full_lookup is not None else vectors
            if hist_positions:
                # Profil : moyenne des vecteurs d'historique, requête : item cible.
                profile = normalize(source[hist_positions].mean(axis=0, keepdims=True))[0]
                sims = source[hist_positions] @ vectors[pos]
                output.append([float(profile@vectors[pos]),float(sims.max()),float(sims.mean())])
            else:
                output.append([0,0,0])
    return (np.asarray(base), np.asarray(image_features), np.asarray(text_features),
            {'future_history_entries_filtered':bad_history,'target_history_entries_removed':target_removed,
             'history_catalog_coverage':covered/max(1,possible)})
