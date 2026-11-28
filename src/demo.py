"""Démonstration locale : recherche et score réellement sauvegardé."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .retrieval import ContentIndex


def example(item_id=None,k=5):
    saved = json.loads(Path('reports/metrics/ctr_demo.json').read_text(encoding='utf-8'))
    item_id = saved['item_id'] if item_id is None else item_id
    catalog = pd.read_csv('data/processed/catalog.csv').set_index('item_id')
    with np.load('data/processed/catalog_vectors.npz') as data:
        ids = data['item_ids']
        visual = ContentIndex(ids,data['image']).query(item_id,k)
        fused = ContentIndex(ids,np.column_stack([data['image'],data['text']])).query(item_id,k)
    def decorate(neighbors):
        return [{'item_id':i,'title':str(catalog.loc[i,'item_title']),'cosine':s} for i,s in neighbors]
    return {'query':{'item_id':item_id,'title':str(catalog.loc[item_id,'item_title'])},
            'visual_neighbors':decorate(visual),'image_text_recommendations':decorate(fused),
            'ctr_example':saved if item_id==saved['item_id'] else None,
            'limits':'Embeddings fournis, sans vignettes sources. Score CTR disponible pour le seul événement de démonstration sauvegardé.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--item-id',type=int)
    parser.add_argument('--k',type=int,default=5)
    args = parser.parse_args()
    print(json.dumps(example(args.item_id,args.k),ensure_ascii=False,indent=2))
