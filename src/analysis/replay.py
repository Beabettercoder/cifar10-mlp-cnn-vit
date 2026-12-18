from pathlib import Path
import sys, json, yaml, torch, numpy as np, importlib.metadata as md
from src.models import build_model
from src.data.datasets import load_dataset_splits, normalize_batch, build_permutation
from src.engine.trainer import _evaluate_split, set_global_seed
base=yaml.safe_load(Path('configs/base.yaml').read_text())['data']
print(sys.version.split()[0], torch.cuda.get_device_name(), torch.version.cuda)
for package in ['torch','torchvision','numpy','pandas','scikit-learn','matplotlib','PyYAML','scipy']:
    try: print(package,md.version(package))
    except md.PackageNotFoundError: pass
d=load_dataset_splits('cifar10',base)
device=torch.device('cuda:0')
x=normalize_batch(d.test_x,d.mean,d.std).cuda()
y=d.test_y.cuda()
@torch.no_grad()
def infer(m,X): return torch.cat([m(a) for a in X.split(256)])
print('run,bf16_acc,changed_labels,max_prob_fp16_delta,fp32_acc,permuted_acc,remapped_acc,changed_after_remap,max_logit_delta')
for f in sorted(Path('logs').glob('exp1_cifar10_*_s*')):
    a=json.loads((f/'summary.json').read_text())
    set_global_seed(a['seed'])
    m=build_model(a['model_cfg'],base['cifar10']).to(device)
    m.load_state_dict(torch.load(f/'selected.pt',map_location='cpu',weights_only=True)['model_state'])
    m.eval()
    z=np.load(f/'test_predictions.npz')
    assert np.array_equal(z['y_true'],y.cpu().numpy())
    acc,_,p=_evaluate_split(m,d.test_x,d.test_y,d.mean,d.std,build_permutation('none',32,7103),256,device,True)
    old=infer(m,x)
    fam=a['model_family']
    perm=build_permutation('pixel' if fam=='mlp' else 'patch4',32,7103)
    xp=perm.apply(x)
    new=infer(m,xp)
    def score(t): return int((t.argmax(1)==y).sum())/len(y)
    record=[f.name,acc,int(np.sum(p.argmax(1)!=z['y_pred'])),float(np.max(np.abs(p.astype(np.float16)-z['probs']))),score(old),score(new)]
    with torch.no_grad():
        if fam=='mlp':
            W=m.stem_fc.weight
            W.copy_(perm.apply(W.view(-1,3,32,32)).flatten(1))
        if fam=='vit':
            pe=m.pos_embed[:,1:]
            pe.copy_(pe[:,np.random.default_rng(7103).permutation(64)])
    if fam!='cnn':
        restored=infer(m,xp)
        record.extend([score(restored),int((restored.argmax(1)!=old.argmax(1)).sum()),float((old-restored).abs().max())])
    else: record.extend(['','',''])
    print(','.join(map(str,record)),flush=True)
