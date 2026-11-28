"""Exécuter : python -m src.run --config configs/baseline.json."""
import argparse
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, roc_auc_score,
                             RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler, normalize

from .data import file_identity, load_catalog, load_full_vectors, load_interactions, split_events
from .features import build_features
from .retrieval import ContentIndex


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def scores(y, p):
    return {'log_loss':float(log_loss(y,p)), 'roc_auc':float(roc_auc_score(y,p)),
            'average_precision':float(average_precision_score(y,p)), 'brier':float(brier_score_loss(y,p))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/baseline.json')
    parser.add_argument('--source-root')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    root = Path(args.source_root or config['source_root'])
    raw = root/'item_raw_feature.parquet'
    interactions = root/config['interaction_path']
    for folder in ['reports/metrics','reports/figures','data/processed','outputs']:
        Path(folder).mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    print('Chargement catalogue', flush=True)
    catalog = load_catalog(raw, config['catalog_size'], config['seed'])
    image = normalize(np.stack(catalog.img_emb_CLIPRN50).astype('float32'))
    text = normalize(np.stack(catalog.txt_emb_BERT).astype('float32'))
    if not np.isfinite(image).all() or not np.isfinite(text).all():
        raise ValueError('Embeddings non finis')
    full = None
    if config.get('full_history_vectors', False):
        print('Chargement des vecteurs de tous les items sources', flush=True)
        full = load_full_vectors(raw)
        # Cache local pour la démonstration ; fichier lourd ignoré par Git.
        np.savez('data/processed/full_item_vectors.npz',
                 item_ids=full[0], image=full[1], text=full[2])
    print('Lecture des interactions par lots', flush=True)
    events, audit = load_interactions(interactions, catalog.item_id)
    splits, boundaries = split_events(events, catalog.item_id.to_numpy(), config['seed'],
                                     config['train_fraction'], config['valid_fraction'])
    audit.update({'catalog_rows':len(catalog),'sample_events':len(events),
                  'catalog_nulls':{k:int(v) for k,v in catalog.isna().sum().items()},
                  'event_nulls':{k:int(v) for k,v in events.isna().sum().items()},
                  'zero_image_vectors':int((np.linalg.norm(image,axis=1)==0).sum()),
                  'zero_text_vectors':int((np.linalg.norm(text,axis=1)==0).sum()),
                  'source_metadata':{'items':file_identity(raw),'interactions':file_identity(interactions)},
                  'boundaries':boundaries,'splits':{}})
    matrices = {}
    for name, frame in splits.items():
        print('Features', name, len(frame), flush=True)
        base, visual, semantic, history_audit = build_features(frame,catalog,image,text,full)
        matrices[name] = {'tabular':base, 'image':visual, 'text':semantic,
                          'multimodal':np.column_stack([base,visual,semantic])}
        audit['splits'][name] = {'rows':len(frame),'users':int(frame.user_id.nunique()),'items':int(frame.item_id.nunique()),
                                'click_rate':float(frame.label.mean()),'timestamp_min':int(frame.timestamp.min()),
                                'timestamp_max':int(frame.timestamp.max()),**history_audit}
        frame[['user_id','item_id','timestamp','label']].to_csv(f'data/processed/{name}_manifest.csv',index=False)
    save_json('reports/metrics/data_audit.json',audit)
    train_y = splits['train'].label.to_numpy()
    labels = {name:frame.label.to_numpy() for name,frame in splits.items()}
    models = {}
    feature_modes = {}
    for mode in ['tabular','image','text','multimodal']:
        models['logistic_'+mode] = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1,random_state=config['seed']))
        feature_modes['logistic_'+mode] = mode
    models['boosting_tabular'] = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,
                                                               early_stopping=False,random_state=config['seed'])
    feature_modes['boosting_tabular'] = 'tabular'
    predictions = {'mean_rate':{s:np.full(len(labels[s]),train_y.mean()) for s in ['validation','test']}}
    fit_seconds = {}
    # Test : aucune métrique calculée avant le choix des modèles sur validation.
    for name,model in models.items():
        print('Entraînement',name,flush=True)
        mode = feature_modes[name]
        t = time.perf_counter()
        model.fit(matrices['train'][mode],train_y)
        fit_seconds[name] = time.perf_counter()-t
        predictions[name] = {s:model.predict_proba(matrices[s][mode])[:,1] for s in ['validation','test']}
    validation = {name:scores(labels['validation'],p['validation']) for name,p in predictions.items()}
    best = min(predictions,key=lambda n:validation[n]['log_loss'])
    best_trainable = min(models,key=lambda n:validation[n]['log_loss'])
    ensemble_members = [best_trainable, 'boosting_tabular' if best_trainable != 'boosting_tabular' else 'logistic_multimodal']
    blend = {s:np.mean([predictions[n][s] for n in ensemble_members],axis=0) for s in ['validation','test']}
    blend_validation = scores(labels['validation'],blend['validation'])
    retained = blend_validation['log_loss'] < validation[best]['log_loss']
    predictions['ensemble_candidate'] = blend
    validation['ensemble_candidate'] = blend_validation
    selected = 'ensemble_candidate' if retained else best
    selection = {'criterion':'validation_log_loss','best_individual':best,'ensemble_members':ensemble_members,
                 'ensemble_retained':retained,'selected':selected,'test_used_for_selection':False}
    save_json('reports/metrics/selection.json',selection)
    results = []
    for name,pred in predictions.items():
        for split in ['validation','test']:
            results.append({'model':name,'split':split,**scores(labels[split],pred[split])})
    metrics = pd.DataFrame(results)
    metrics.to_csv('reports/metrics/ctr_metrics.csv',index=False)
    save_json('reports/metrics/ctr_metrics.json',results)
    # Audit d'erreurs : rangs par confiance ; pas de F1 à seuil optimisé sur test.
    error_frame = splits['test'][['item_id','label']].copy()
    error_frame['probability'] = predictions[selected]['test']
    error_frame['error_type'] = np.where(error_frame.label==0,'negative_high_score','positive_low_score')
    hard_neg = error_frame[error_frame.label==0].nlargest(10,'probability')
    hard_pos = error_frame[error_frame.label==1].nsmallest(10,'probability')
    pd.concat([hard_neg,hard_pos]).to_csv('reports/metrics/error_examples.csv',index=False)
    segments = []
    coverage = matrices['test']['tabular'][:,-1].astype(bool)
    for name,mask in [('history_available',coverage),('history_unavailable',~coverage)]:
        if len(np.unique(labels['test'][mask]))==2:
            segments.append({'segment':name,'rows':int(mask.sum()),**scores(labels['test'][mask],predictions[selected]['test'][mask])})
    save_json('reports/metrics/segments.json',segments)
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    for name in ['mean_rate','logistic_tabular','boosting_tabular','logistic_multimodal']:
        RocCurveDisplay.from_predictions(labels['test'],predictions[name]['test'],name=name,ax=axes[0])
        PrecisionRecallDisplay.from_predictions(labels['test'],predictions[name]['test'],name=name,ax=axes[1])
    fig.tight_layout()
    fig.savefig('reports/figures/ctr_curves.png',dpi=140)
    plt.close(fig)
    # Quatre représentations du même catalogue ; aucune popularité dans les voisins.
    tags = MultiLabelBinarizer(sparse_output=True).fit_transform(catalog.item_tags)
    tfidf = TfidfVectorizer(max_features=10000,strip_accents='unicode',lowercase=True).fit_transform(catalog.item_title.fillna(''))
    from scipy.sparse import hstack, csr_matrix
    fusion = hstack([normalize(tags),csr_matrix(image),csr_matrix(text)]).tocsr()/np.sqrt(3)
    vectors = {'attributes':tags,'image':image,'text':tfidf,'multimodal':fusion}
    # Les matrices creuses sont acceptées par KNN ; validation finie dans leur stockage.
    examples = []
    queries = catalog.item_id.iloc[[0,100,500]].tolist()
    for mode,v in vectors.items():
        dense = v.toarray() if hasattr(v,'toarray') else v
        index = ContentIndex(catalog.item_id,dense)
        for query in queries:
            title = str(catalog.loc[catalog.item_id==query,'item_title'].iloc[0])
            neighbors = index.query(query,config['k'])
            examples.append({'mode':mode,'query_id':int(query),'query_title':title,'neighbors':[
                {'item_id':i,'cosine':s,'title':str(catalog.loc[catalog.item_id==i,'item_title'].iloc[0])} for i,s in neighbors]})
    save_json('reports/metrics/retrieval_examples.json',examples)
    np.savez_compressed('data/processed/catalog_vectors.npz',item_ids=catalog.item_id.to_numpy(),image=image,text=text)
    catalog[['item_id','item_title','item_tags']].to_csv('data/processed/catalog.csv',index=False)
    demo_frame = splits['test'].iloc[0]
    demo = {'item_id':int(demo_frame.item_id),'observed_label':int(demo_frame.label),
            'predicted_click_probability':float(predictions[selected]['test'][0]),'model':selected,
            'scope':'Exemple issu du test local, contenus vidéo MicroLens'}
    save_json('reports/metrics/ctr_demo.json',demo)
    joblib.dump({'models':models,'feature_modes':feature_modes,'selection':selection},'data/processed/models.joblib')
    versions = {p:importlib.metadata.version(p) for p in ['numpy','pandas','pyarrow','scikit-learn','scipy','matplotlib']}
    save_json('reports/metrics/run_metadata.json',{'utc':datetime.now(timezone.utc).isoformat(),'config':config,
               'python':platform.python_version(),'versions':versions,'elapsed_seconds':time.perf_counter()-start,
               'fit_seconds':fit_seconds,'sample_item_ids':catalog.item_id.tolist()})
    print(metrics.to_string(index=False),flush=True)
    print('Modèle retenu sur validation :',selected,flush=True)


if __name__ == '__main__':
    main()
