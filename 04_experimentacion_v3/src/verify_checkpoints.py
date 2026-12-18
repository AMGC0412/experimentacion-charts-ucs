"""Verify checkpoint identity, split provenance, dimensions and finite weights."""
import torch
from common import ROOT,read,write,sha
torch.set_num_threads(2)
splits=read(ROOT/'data/splits.json');records=[]
for base in [ROOT,ROOT/'candidates/hybrid']:
    observed=set()
    for p in sorted((base/'results/training').glob('fold[0-4]_*.json')):
        r=read(p);assert r['complete'];cp=base/r['checkpoint'];assert sha(cp)==r['checkpoint_hash']
        observed.add((r['fold'],r['condition'],r['stage'],r['seed']))
        assert 16<=len(r['history'])<=64
        assert [e['epoch'] for e in r['history']]==list(range(1,len(r['history'])+1))
        ck=torch.load(cp,map_location='cpu',weights_only=False)
        assert ck['manifest_hash']==sha(ROOT/'data/manifest.json') and ck['protocol_hash']==sha(ROOT/'protocol.json')
        assert ck['epoch']==r['best_epoch'] and ck['code_hash']==r['code_hash'] and ck['split']==splits[r['fold']]
        assert ck['seed']==r['seed'] and ck['stage']==r['stage'] and ck['condition']==r['condition']
        for key,n in [('audio',244),('pose',127)]:
            assert ck['stats'][key+'_mean'].shape==(n,) and ck['stats'][key+'_std'].shape==(n,)
            assert (ck['stats'][key+'_std']>0).all()
        assert all(torch.isfinite(v).all() for v in ck['state'].values())
        records.append({'checkpoint':str(cp.relative_to(ROOT)),'sha256':r['checkpoint_hash'],'finite':True,'split_and_epoch_verified':True})
    stages=['placement','selector'] if base==ROOT else ['placement']
    assert observed=={(f,c,stage,seed) for f in range(5) for c in ['audio','multimodal','rhythm_only'] for stage in stages for seed in [11,23,37]}
assert len(records)==135
deployment=read(ROOT/'results/refit_runs.json');assert len(deployment['runs'])==12
for r in deployment['runs']:
    cp=ROOT/r['checkpoint'];assert r['complete'] and sha(cp)==r['checkpoint_hash']
    ck=torch.load(cp,map_location='cpu',weights_only=False)
    assert ck['signature']==deployment['signature'] and ck['epochs']==r['epochs'] and ck['manifest_hash']==sha(ROOT/'data/manifest.json')
    assert all(torch.isfinite(v).all() for v in ck['state'].values())
write(ROOT/'results/checkpoint_verification.json',{'passed':True,'comparative_networks':135,'deployment_networks':12,'comparative_checkpoints':records})
print('Verified 135 comparative and 12 deployment checkpoints')
