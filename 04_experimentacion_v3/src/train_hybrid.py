"""Second prespecified placement candidate; uses identical training/validation rules."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,shutil
import torch
from common import ROOT,read,write,sha,digest
import train
from dataset import Corpus,P
from hybrid import HybridPlacementNet
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fold',type=int);parser.add_argument('--seed',type=int);parser.add_argument('--condition',choices=P['conditions']);args=parser.parse_args()
    sub=ROOT/'candidates/hybrid';sub.mkdir(parents=True,exist_ok=True)
    (sub/'models').mkdir(exist_ok=True)
    for rel in ['protocol.json','data/manifest.json','data/splits.json']:
        path=sub/rel;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert sha(path)==sha(ROOT/rel)
        else:shutil.copy2(ROOT/rel,path)
    signature=digest({'base_code':train.code_hash(),'candidate_code':sha(ROOT/'src/hybrid.py'),'training_wrapper':sha(__file__),'search_protocol':sha(ROOT/'search_protocol.json')})
    write(sub/'results/training_lock.json',{'code_hash':signature,'search_protocol_hash':sha(ROOT/'search_protocol.json'),'original_protocol_hash':sha(ROOT/'protocol.json')})
    train.ROOT=sub;train.PlacementNet=HybridPlacementNet;torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    corpus=Corpus();runs=[]
    for split in read(ROOT/'data/splits.json'):
        if args.fold is not None and split['fold']!=args.fold:continue
        corpus.configure(split);corpus.enable_gpu_cache('cuda')
        for condition in ([args.condition] if args.condition else P['conditions']):
            for seed in ([args.seed] if args.seed else P['seeds']):runs.append(train.train_one(corpus,condition,seed,'placement','cuda',signature))
    write(sub/'results/training_runs.json',{'code_hash':signature,'runs':runs})
if __name__=='__main__':main()
