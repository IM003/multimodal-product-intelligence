"""Index de voisins cosinus, sans dépendance aux labels de clic."""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


class ContentIndex:
    def __init__(self, item_ids, vectors):
        self.item_ids = np.asarray(item_ids)
        if len(np.unique(self.item_ids)) != len(self.item_ids):
            raise ValueError('Identifiants dupliqués')
        if len(vectors) != len(self.item_ids) or not np.isfinite(vectors).all():
            raise ValueError('Vecteurs invalides')
        self.vectors = normalize(vectors)
        self.index = NearestNeighbors(metric='cosine', algorithm='brute', n_jobs=1).fit(self.vectors)

    def query(self, item_id, k=5):
        positions = np.flatnonzero(self.item_ids == item_id)
        if len(positions) != 1:
            raise KeyError(item_id)
        if k < 1 or k >= len(self.item_ids):
            raise ValueError('K doit être entre 1 et la taille du catalogue moins 1')
        distances, indices = self.index.kneighbors(self.vectors[positions], n_neighbors=k+1)
        result = [(int(self.item_ids[i]), float(np.clip(1-d, -1, 1)))
                  for d, i in zip(distances[0], indices[0]) if self.item_ids[i] != item_id]
        return sorted(result, key=lambda x: (-x[1], x[0]))[:k]
