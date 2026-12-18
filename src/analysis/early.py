from pathlib import Path
from dataclasses import replace
import json, torch
from src.run_all import _load_yaml,build_stage_specs
from src.data.datasets import load_dataset_splits
from src.engine.trainer import run_single_experiment
base=_load_yaml('configs/base.yaml')
ex=_load_yaml('configs/experiments.yaml')
specs=build_stage_specs('stage5_depth_res',base,ex,Path('results/calibrated_hparams.json'))
data=load_dataset_splits('cifar10',base['data'])
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--output', type=Path,default=Path('reproduction/results/early'))
root=parser.parse_args().output
for s in specs:
    if s.group!='exp4_cnn_d20_plain_nonorm': continue
    for lr in (0.01,0.001):
        a=replace(s,run_id=f'd20_{lr}_s{s.seed}',lr=lr,grad_log_epochs=[1,5,10])
        print(a.run_id,flush=True)
        run_single_experiment(a,data,base,root,torch.device('cuda:0'),diagnostic_epochs=10)
