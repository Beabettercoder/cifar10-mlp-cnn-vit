"""Recompute seed-paired contrasts, class-level errors and calibration from archived evidence."""
import argparse
from pathlib import Path
import json
from itertools import product
import numpy as np
import pandas as pd


def run(logs, results):
    runs = pd.read_csv(results / 'runs.csv')
    pairs, by_seed, summary = [], [], []
    def contrast(label, family, g0, g1):
        def frame(g):
            return runs.loc[(runs.model_family == family) & (runs.group == g)].set_index('seed').sort_index()
        a, b = frame(g0), frame(g1)
        assert a.index.is_unique and b.index.is_unique
        ix = a.index.intersection(b.index)
        assert len(ix) >= 3
        delta = (b.loc[ix, 'test_acc'] - a.loc[ix, 'test_acc']) * 100
        # Exact empirical distribution of bootstrap seed means (n=3 or 5).
        means = np.array(list(product(delta, repeat=len(ix)))).mean(axis=1)
        lo, hi = np.quantile(means, [.025, .975])
        pairs.append(dict(condition=label, family=family, baseline=g0, comparison=g1,
                          n=len(ix), lr_a=a.lr.iloc[0], lr_b=b.lr.iloc[0], change_pp=delta.mean(),
                          var_pp2=delta.var(ddof=1), lo=lo, hi=hi, improved=int((delta > 0).sum())))
        for seed in ix:
            by_seed.append(dict(condition=label, family=family, seed=seed, run_a=a.loc[seed,'run_id'],
                                run_b=b.loc[seed,'run_id'], change_pp=delta[seed]))
    fams = ['mlp','cnn','vit']
    for fam in fams:
        for key in ['pixel','patch4','patch8']:
            contrast(key,fam,'exp1_cifar10_anchor','exp3_perm_'+key)
    contrast('noPE_patch4','vit','exp3_vit_nope','exp3_vit_sanity_nope_patch4')
    for family, depths in [('mlp',[2,4,8,16,32]),('cnn',[8,14,20,32,44,56]),('vit',[1,2,4,6,8,12])]:
        for d in depths:
            tag=f'exp4_{family}_d{d}_'
            a,b=('nores','fullres') if family=='vit' else ('plain_bn','res_bn')
            left='exp1_cifar10_anchor' if family=='mlp' and d==4 else tag+a
            right='exp1_cifar10_anchor' if family=='vit' and d==4 else tag+b
            contrast(f'res_d{d}',family,left,right)
            if family=='vit' and d in (4,12):
                contrast(f'keep_attn_vs_keep_ffn_d{d}',family,tag+'no_attn_res',tag+'no_mlp_res')
    for name, rows in [('paired',pairs),('paired_runs',by_seed)]:
        pd.DataFrame(rows).to_csv(results/(name+'.csv'),index=False,float_format='%.8g')

    flags, details, shifts, examples = [], [], [], []
    gallery=pd.read_csv(results/'high_conf_errors.csv')
    classes='airplane automobile bird cat deer dog frog horse ship truck'.split()
    base_labels=None
    for seed,r in runs.loc[runs.group=='exp1_cifar10_anchor'].groupby('seed'):
        masks=[]
        for fam in fams:
            path=logs/r.loc[r.model_family==fam,'run_id'].item()
            meta=json.loads((path/'summary.json').read_text('utf8'))
            assert (path/'selected.pt').is_file()
            z=np.load(path/'test_predictions.npz', allow_pickle=False)
            y, pred, probs = z['y_true'], z['y_pred'], z['probs']
            assert y.shape==pred.shape==(10000,) and probs.shape==(10000,10)
            if base_labels is None: base_labels=y
            assert np.array_equal(y,base_labels) and np.isfinite(probs).all()
            cm=np.bincount(y*10+pred,minlength=100).reshape(10,10)
            assert np.array_equal(cm,meta['confusion_matrix'])
            assert abs((y==pred).mean()-meta['test_acc'])<1.e-10
            # Archived probabilities are fp16, so compare stored decisions, not rounded argmax.
            assert (probs[np.arange(len(y)),pred]==probs.max(1)).all()
            masks.append(pred==y)
            for row in gallery.itertuples():
                i=row.test_idx
                assert classes[y[i]]==row.true_label
                if seed==17:
                    assert classes[pred[i]]==getattr(row,fam+'_pred')
                    assert abs(float(probs[i].max())-getattr(row,fam+'_conf'))<1.e-6
                examples.append(dict(test_idx=i,seed=seed,family=fam,truth=classes[y[i]],
                                     predicted=classes[pred[i]],confidence=float(probs[i].max())))
            errors=int((y!=pred).sum())
            details.append(dict(seed=seed,family=fam,errors=errors,cat_dog=cm[3,5],dog_cat=cm[5,3],
                                cat_dog_pct=100*(cm[3,5]+cm[5,3])/errors,
                                high_conf_wrong=int(((y!=pred)&(probs.max(1).astype(float)>=.95)).sum())))
        codes=np.asarray([4,2,1]) @ np.stack(masks).astype(int)
        for k,v in enumerate(np.bincount(codes,minlength=8)):
            flags.append(dict(seed=seed,pattern=f'{k:03b}',count=v))
    for row in runs.loc[runs.group.isin(['exp1_cifar10_anchor','exp3_noaug'])].itertuples():
        grid=json.loads((logs/row.run_id/'summary.json').read_text('utf8'))['shift_grid_acc']
        center=100*grid['0,0']
        for offset in (4,8):
            a=100*np.mean([grid[f'{i},{j}'] for i,j in [(0,offset),(offset,0),(-offset,0),(0,-offset)]])
            shifts.append(dict(family=row.model_family,augment=row.augment,seed=row.seed,
                               offset=offset,center=center,shifted=a,drop_pp=center-a))
    for name, rows in [('overlap', flags),('errors',details),('cases',examples),('translation',shifts)]:
        x=pd.DataFrame(rows)
        x.to_csv(results/(name+'_by_seed.csv'),index=False)
        keys={'cases':['test_idx','family'],'overlap':['pattern'],'errors':['family'],
              'translation':['family','augment','offset']}[name]
        if name=='cases':
            x['correct']=x.truth==x.predicted
            print(x.groupby(keys).correct.sum().unstack().to_string())
        else:
            cols=[k for k in x if k not in keys+['seed']]
            agg=x.groupby(keys)[cols].agg(['mean','var'])
            agg.columns=['_'.join(k) for k in agg]
            agg.to_csv(results/(name+'_stats.csv'),float_format='%.6f')
            print(agg.round(3).to_string())
    print('Verified 15 sets of archived predictions, 150,000 decisions and 8 gallery images by index.')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--logs',type=Path,default=Path('logs'))
    ap.add_argument('--results',type=Path,default=Path('results'))
    a=ap.parse_args()
    run(a.logs,a.results)
