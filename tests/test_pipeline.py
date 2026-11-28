import numpy as np
import pandas as pd
import pytest

from src.data import split_events, validate_splits
from src.features import build_features
from src.retrieval import ContentIndex


def test_temporal_and_item_boundaries():
    frame = pd.DataFrame([{'item_id':i,'timestamp':t,'label':t%2}
                          for i in range(1,101) for t in range(100)])
    splits, _ = split_events(frame,np.arange(1,101),42)
    validate_splits(splits)
    assert max(splits['train'].timestamp) < min(splits['validation'].timestamp)
    assert not set(splits['train'].item_id) & set(splits['test'].item_id)


def test_detect_product_leak():
    splits = {name:pd.DataFrame({'item_id':[1,2],'timestamp':[t,t+1],'label':[0,1]})
              for name,t in [('train',1),('validation',5),('test',9)]}
    with pytest.raises(ValueError,match='Fuite'):
        validate_splits(splits)


def test_history_future_and_target_do_not_affect_features():
    catalog = pd.DataFrame({'item_id':[1,2,3],'item_tags':[[1],[2],[3]],'item_title':['a','b','c']})
    vectors = np.eye(3)
    dirty = pd.DataFrame([{'item_id':1,'timestamp':100,'hist_seq':[2,3,1], 'hist_seq_ts':[90,110,80]}])
    clean = pd.DataFrame([{'item_id':1,'timestamp':100,'hist_seq':[2], 'hist_seq_ts':[90]}])
    a = build_features(dirty,catalog,vectors,vectors)
    b = build_features(clean,catalog,vectors,vectors)
    for x,y in zip(a[:3],b[:3]):
        np.testing.assert_allclose(x,y)
    assert a[3]['future_history_entries_filtered']==1
    assert a[3]['target_history_entries_removed']==1


def test_cosine_neighbors_exclude_self():
    index = ContentIndex([10,20,30],np.array([[1,0],[.99,.01],[0,1]]))
    result = index.query(10,2)
    assert [i for i,_ in result]==[20,30]
    assert result[0][1] > result[1][1]
    with pytest.raises(KeyError):
        index.query(99)


def test_reject_nan_vectors():
    with pytest.raises(ValueError):
        ContentIndex([1,2],np.array([[np.nan,0],[1,0]]))


def test_saved_run_integrity():
    import json
    from pathlib import Path
    path = Path('reports/metrics/data_audit.json')
    if not path.exists():
        pytest.skip('Exécuter le pipeline avant le contrôle des artefacts')
    splits = {name:pd.read_csv(f'data/processed/{name}_manifest.csv') for name in ['train','validation','test']}
    validate_splits(splits)
    metrics = pd.read_csv('reports/metrics/ctr_metrics.csv')
    assert np.isfinite(metrics.select_dtypes('number')).all().all()
    selection = json.loads(Path('reports/metrics/selection.json').read_text())
    candidates = metrics[metrics.split=='validation']
    assert selection['selected']==candidates.sort_values('log_loss').iloc[0].model
