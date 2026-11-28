"""Lecture par lots et découpage temporel avec contenus disjoints."""
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def file_identity(path):
    # Empreinte de pied Parquet et taille : identité rapide, pas un SHA complet.
    with open(path, 'rb') as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        digest = hashlib.sha256(stream.read()).hexdigest()
    return {'bytes': path.stat().st_size, 'footer_sha256': digest}


def load_catalog(path, size, seed):
    ids = pq.read_table(path, columns=['item_id']).column(0).to_numpy()
    selected = np.sort(np.random.default_rng(seed).choice(ids[ids > 0], size, replace=False))
    pieces = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
        frame = batch.to_pandas()
        pieces.append(frame[frame.item_id.isin(selected)])
    return pd.concat(pieces).sort_values('item_id').reset_index(drop=True)


def load_full_vectors(path):
    # Vecteurs BERT et CLIP de TOUS les items sources : sert aux similarités
    # avec l'historique, y compris pour les items hors du sous-catalogue.
    # Remplissage direct depuis les lots pour limiter le pic mémoire.
    reader = pq.ParquetFile(path)
    n = reader.metadata.num_rows
    ids = np.full(n, -1, dtype=np.int64)
    image = np.zeros((n, 1024), dtype=np.float32)
    text = np.zeros((n, 768), dtype=np.float32)
    position = 0
    for batch in reader.iter_batches(batch_size=8192,
                                     columns=['item_id', 'txt_emb_BERT', 'img_emb_CLIPRN50']):
        size = batch.num_rows
        columns = batch.to_pydict()
        ids[position:position + size] = np.asarray(columns['item_id'], dtype=np.int64)
        text[position:position + size] = np.asarray(columns['txt_emb_BERT'], dtype=np.float32)
        image[position:position + size] = np.asarray(columns['img_emb_CLIPRN50'], dtype=np.float32)
        position += size
    if position != n:
        raise ValueError('Lecture incomplète des vecteurs sources')
    from sklearn.preprocessing import normalize
    return ids, normalize(image), normalize(text)


def load_interactions(path, item_ids):
    pieces, total, positives = [], 0, 0
    source_users, source_items = set(), set()
    columns = ['user_id','item_id','timestamp','hist_seq','hist_seq_ts','label']
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32768, columns=columns):
        frame = batch.to_pandas()
        total += len(frame)
        positives += int(frame.label.sum())
        source_users.update(frame.user_id.unique().tolist())
        source_items.update(frame.item_id.unique().tolist())
        pieces.append(frame[frame.item_id.isin(item_ids)])
    frame = pd.concat(pieces, ignore_index=True)
    duplicates = int(frame.duplicated(['user_id','item_id','timestamp']).sum())
    frame = frame.drop_duplicates(['user_id','item_id','timestamp']).reset_index(drop=True)
    return frame, {'source_rows': total, 'source_users':len(source_users), 'source_items':len(source_items),
                   'source_click_rate': positives/total, 'sample_duplicate_events_removed':duplicates}


def split_events(frame, item_ids, seed, train_fraction=0.7, valid_fraction=0.15):
    if not (0 < train_fraction < 1 and 0 < valid_fraction < 1-train_fraction):
        raise ValueError('Proportions de split invalides')
    t1, t2 = np.quantile(frame.timestamp, [train_fraction, train_fraction+valid_fraction]).astype(np.int64)
    shuffled = np.random.default_rng(seed+1).permutation(item_ids)
    n = len(shuffled)
    p1, p2 = int(train_fraction*n), int((train_fraction+valid_fraction)*n)
    groups = [set(shuffled[:p1]),set(shuffled[p1:p2]),set(shuffled[p2:])]
    windows = [frame.timestamp < t1, (frame.timestamp >= t1)&(frame.timestamp < t2), frame.timestamp >= t2]
    splits = {name: frame[window & frame.item_id.isin(group)].copy().reset_index(drop=True)
              for name, window, group in zip(['train','validation','test'], windows, groups)}
    validate_splits(splits)
    return splits, {'t1':int(t1),'t2':int(t2),'discarded_for_group_time_protocol':len(frame)-sum(map(len,splits.values()))}


def validate_splits(splits):
    names = list(splits)
    for i, a in enumerate(names):
        if len(splits[a]) == 0 or set(splits[a].label.unique()) != {0,1}:
            raise ValueError('Split vide ou cible invalide')
        for b in names[i+1:]:
            if set(splits[a].item_id) & set(splits[b].item_id):
                raise ValueError('Fuite de contenus entre splits')
            if splits[a].timestamp.max() >= splits[b].timestamp.min():
                raise ValueError('Frontières temporelles non strictes')
