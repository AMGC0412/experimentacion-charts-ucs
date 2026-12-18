"""Nested calibration, free-running outer evaluation, controls and SSC round trips."""
from pathlib import Path
from collections import defaultdict
import argparse,json,gzip,sys,time
import numpy as np
import torch
try:import pandas as pd
except ModuleNotFoundError:
    sys.path.append(str(Path(sys.base_prefix)/'Lib/site-packages'))
    import pandas as pd
from common import ROOT,PREVIOUS,read,write,sha,digest
from dataset import Corpus,P
from inference import load_ensemble,placement_probabilities,select_steps,pick_peaks
from timing import time_f1
from metrics_v2 import score,contact_violations
from export_ssc import ssc_text,verify_export

def safe(x):
    if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
    if isinstance(x,list):return [safe(v) for v in x]
    if isinstance(x,(float,np.floating)) and not np.isfinite(x):return None
    if isinstance(x,np.generic):return x.item()
    return x
def macro(rows,predictions,truths):
    values=defaultdict(list)
    for row in rows:values[row['song_id']].append(score(predictions[row['chart_id']],truths[row['chart_id']])['onset_panel_f1_50ms'])
    return float(np.mean([np.mean(v) for v in values.values()]))
def tune(corpus,rows,probs,selectors,fold,condition,truths,key):
    path=ROOT/'results/calibration'/f'fold{fold}_{condition}.json'
    if path.exists() and read(path).get('cache_key')==key and read(path).get('complete'):return read(path)
    curve=[];base={r['chart_id']:pick_peaks(probs[r['chart_id']],corpus.features[r['song_id']]['times'],min(P['event_thresholds'])) for r in rows}
    for threshold in P['event_thresholds']:
        bysong=defaultdict(list)
        for row in rows:
            cid=row['chart_id'];ix=base[cid][probs[cid][base[cid]]>=threshold];t=corpus.features[row['song_id']]['times'][ix];truth=np.array(sorted({e['time'] for e in truths[cid]}));bysong[row['song_id']].append(time_f1(t,truth))
        curve.append({'threshold':threshold,'time_f1_50ms':float(np.mean([np.mean(v) for v in bysong.values()]))})
    shortlist=sorted(curve,key=lambda r:(r['time_f1_50ms'],r['threshold']),reverse=True)[:3];trials=[]
    if path.exists() and read(path).get('cache_key')==key:trials=read(path).get('joint_trials',[])
    result={'cache_key':key,'complete':False,'timing_curve':curve,'shortlist':shortlist,'joint_trials':trials,'n_validation_songs':len({r['song_id'] for r in rows}),'n_validation_charts':len(rows)}
    for item in shortlist:
        threshold=item['threshold'];peaks={cid:ix[probs[cid][ix]>=threshold] for cid,ix in base.items()}
        for hold in P['hold_thresholds']:
            for decoder in read(ROOT/'evaluation_protocol.json')['decoder_candidates']:
                if any(t['threshold']==threshold and t['hold_threshold']==hold and t['decoder']==decoder for t in trials):continue
                started=time.monotonic();pred=select_steps(corpus.features,rows,peaks,selectors,hold,probabilities=probs,decoder=decoder)
                value=macro(rows,pred,truths);trials.append({'threshold':threshold,'hold_threshold':hold,'decoder':decoder,'onset_panel_f1_50ms':value,'seconds':time.monotonic()-started});write(path,result)
                print('CALIBRATION',fold,condition,threshold,hold,decoder,round(value,4),round(trials[-1]['seconds'],1),flush=True)
    best=max(trials,key=lambda r:(r['onset_panel_f1_50ms'],r['threshold'],r['hold_threshold'],r['decoder']=='joint_map'));result.update(complete=True,selected=best['threshold'],selected_hold_threshold=best['hold_threshold'],selected_decoder=best['decoder'],validation_score=best['onset_panel_f1_50ms']);write(path,result);return result
def bootstrap(deltas):
    groups=[x.to_numpy() for _,x in deltas.groupby(level='artist_group')];sums=np.array([x.sum() for x in groups]);counts=np.array([len(x) for x in groups]);rng=np.random.default_rng(20261205);sample=rng.integers(len(groups),size=(P['bootstrap_repetitions'],len(groups)));draws=sums[sample].sum(1)/counts[sample].sum(1)
    return {'n_songs':len(deltas),'n_artist_clusters':len(groups),'mean_delta':float(deltas.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist(),'wins':int((deltas>0).sum()),'ties':int((deltas==0).sum()),'losses':int((deltas<0).sum())}
def summarize():
    completed=[read(p) for p in sorted((ROOT/'results').glob('fold[0-4]_evaluation.json'))];rows=[r for f in completed for r in f['rows']]
    if not rows:return
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results/chart_metrics.csv',index=False);numeric=[c for c in df.select_dtypes(include='number').columns if c not in ['fold','meter','threshold','hold_threshold']]
    songs=df.groupby(['condition','song_id','artist_group'])[numeric].mean().reset_index();songs.to_csv(ROOT/'results/song_metrics.csv',index=False);means=songs.groupby('condition')[numeric].mean();effects={}
    previous_metrics=PREVIOUS/'results/song_metrics.csv';previous_summary=PREVIOUS/'results/evaluation_summary.json'
    old=pd.read_csv(previous_metrics) if previous_metrics.is_file() and previous_summary.is_file() else None
    for metric in ['onset_panel_f1_50ms','onset_time_f1_50ms']:
        pivot=songs.pivot(index=['song_id','artist_group'],columns='condition',values=metric)
        pairs=[('multimodal','audio'),('audio','rhythm_only'),('audio','audio_zero'),('audio','audio_shifted'),('audio','audio_exchanged'),('multimodal','pose_zero')]
        for a,b in pairs:
            if a in pivot and b in pivot:effects[f'{metric}:{a}_minus_{b}']=bootstrap((pivot[a]-pivot[b]).dropna())
        if old is not None:
            for condition in ['audio','multimodal']:
                baseline=old[old.condition==condition].set_index(['song_id','artist_group'])[metric]
                if condition in pivot:effects[f'{metric}:v3_{condition}_minus_v2_{condition}']=bootstrap((pivot[condition]-baseline).dropna())
    known=df[df.song_type!='UNKNOWN'].groupby(['condition','song_id'])['onset_panel_f1_50ms'].mean().groupby('condition').mean().to_dict()
    primary={k.replace('onset_panel_f1_50ms:',''):v for k,v in effects.items() if k.startswith('onset_panel_f1_50ms:')}
    summary={'study_type':P['study'],'completed_folds':len(completed),'songs':int(songs.song_id.nunique()),'charts':int(df.chart_id.nunique()),'artists':int(songs.artist_group.nunique()),'macro_song_metrics':means.to_dict(orient='index'),'primary_effects':primary,'all_effects':effects,'known_format_sensitivity':known,'thresholds':{str(f['fold']):f['thresholds'] for f in completed},'ssc_exports':[e for f in completed for e in f['exports']],'evaluation_code_hash':sha(__file__),'inference_code_hash':sha(ROOT/'src/inference.py'),'metrics_code_hash':sha(ROOT/'src/metrics_v2.py'),'protocol_hash':sha(ROOT/'protocol.json'),'previous_evaluation_hash':sha(previous_summary) if old is not None else None}
    write(ROOT/'results/evaluation_summary.json',safe(summary));print(means[['onset_panel_f1_50ms','onset_time_f1_50ms','density_ratio']].to_string(),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fold',type=int);parser.add_argument('--validation-only',action='store_true');parser.add_argument('--condition',choices=['audio']);args=parser.parse_args();torch.set_num_threads(2);assert torch.cuda.is_available();corpus=Corpus();truths={r['chart_id']:read(ROOT/r['truth_path']) for r in corpus.manifest['charts']}
    assert args.condition is None or args.validation_only,'Single-condition mode is only for validation diagnostics'
    for split in read(ROOT/'data/splits.json'):
        fold=split['fold']
        if args.fold is not None and args.fold!=fold:continue
        target=ROOT/'results'/f'fold{fold}_evaluation.json'
        signature=digest({'evaluation':sha(__file__),'inference':sha(ROOT/'src/inference.py'),'hybrid':sha(ROOT/'src/hybrid.py'),'metrics':sha(ROOT/'src/metrics_v2.py'),'export':sha(ROOT/'src/export_ssc.py'),'protocol':sha(ROOT/'protocol.json'),'search_protocol':sha(ROOT/'search_protocol.json'),'evaluation_protocol':sha(ROOT/'evaluation_protocol.json'),'data':sha(ROOT/'data/manifest.json'),'checkpoints':{str(p.relative_to(ROOT)):sha(p) for base in [ROOT/'models',ROOT/'candidates/hybrid/models'] for p in sorted(base.glob(f'fold{fold}_*.pt'))}})
        if not args.validation_only and target.exists() and read(target).get('signature')==signature:print('REUSE evaluation fold',fold,flush=True);continue
        val=[r for r in corpus.manifest['charts'] if r['song_id'] in split['validation']];test=[r for r in corpus.manifest['charts'] if r['song_id'] in split['test']];roster=sorted(split['test']);donors={sid:roster[(i+1)%len(roster)] for i,sid in enumerate(roster)};records=[];thresholds={};allpred={};exports=[]
        matched_architecture=None
        for condition in ([args.condition] if args.condition else P['conditions']):
            selectors=load_ensemble(fold,condition,'selector');candidates={}
            for architecture in read(ROOT/'search_protocol.json')['candidates']:
                placement=load_ensemble(fold,condition,'placement',architecture=architecture);vp=placement_probabilities(corpus.songs,corpus.features,val,placement,fold,condition+'_'+architecture)
                key=digest({'evaluation_code':sha(__file__),'inference':sha(ROOT/'src/inference.py'),'search':sha(ROOT/'search_protocol.json'),'evaluation_protocol':sha(ROOT/'evaluation_protocol.json'),'data':sha(ROOT/'data/manifest.json'),'models':[m[2] for m in placement+selectors],'condition':condition,'architecture':architecture});candidates[architecture]=tune(corpus,val,vp,selectors,fold,condition+'_'+architecture,truths,key)
                del placement
            if condition=='audio':matched_architecture=max(candidates,key=lambda a:(candidates[a]['validation_score'],a=='beat_tcn'))
            assert matched_architecture is not None,'Audio must establish the matched architecture first'
            architecture=matched_architecture;selected=dict(candidates[architecture]);selected.update(architecture=architecture,candidates=candidates,architecture_selection='Chosen by audio validation and shared across all conditions to match capacity');thresholds[condition]=selected;placement=load_ensemble(fold,condition,'placement',architecture=architecture)
            print('SELECTED',fold,condition,architecture,selected['selected'],selected['selected_hold_threshold'],flush=True)
            if args.validation_only:
                del placement,selectors;torch.cuda.empty_cache();continue
            names=[condition]+(['audio_zero','audio_shifted','audio_exchanged'] if condition=='audio' else ['pose_zero'] if condition=='multimodal' else [])
            for name in names:
                control='aligned' if name==condition else name;probs=placement_probabilities(corpus.songs,corpus.features,test,placement,fold,condition+'_'+architecture,control,donors);peaks={r['chart_id']:pick_peaks(probs[r['chart_id']],corpus.features[r['song_id']]['times'],selected['selected']) for r in test}
                preds=select_steps(corpus.features,test,peaks,selectors,selected['selected_hold_threshold'],control,donors,probs,decoder=selected['selected_decoder']);allpred[name]=preds
                for row in test:
                    cid=row['chart_id'];events=preds[cid];records.append({'fold':fold,'condition':name,'song_id':row['song_id'],'artist_group':row['artist_group'],'chart_id':cid,'meter':row['meter'],'song_type':row['song_type'],'threshold':selected['selected'],'hold_threshold':selected['selected_hold_threshold'],'decoder':selected['selected_decoder'],**score(events,truths[cid]),'contact_violations':contact_violations(events)})
                print('TEST',fold,name,'charts',len(test),flush=True)
            # Separate conditional diagnostic: true times supplied, no true panels/history.
            oracle={r['chart_id']:np.array(sorted({int(np.argmin(abs(corpus.features[r['song_id']]['times']-e['time']))) for e in truths[r['chart_id']]}),dtype=int) for r in test}
            op=select_steps(corpus.features,test,oracle,selectors,selected['selected_hold_threshold'],decoder=selected['selected_decoder']);diagnostic=[]
            for row in test:
                bytime=defaultdict(set);ref=defaultdict(set);times=corpus.features[row['song_id']]['times']
                for event in op[row['chart_id']]:bytime[event['index']].add(event['lane'])
                for event in truths[row['chart_id']]:ref[int(np.argmin(abs(times-event['time'])))].add(event['lane'])
                diagnostic.append({'song_id':row['song_id'],'chart_id':row['chart_id'],'exact_pattern_accuracy':sum(bytime.get(i,set())==v for i,v in ref.items())/max(1,len(ref))})
            write(ROOT/'results/conditional_diagnostics'/f'fold{fold}_{condition}.json',{'description':'Reference timings supplied for diagnosis only; panels and history generated autonomously. Not an end-to-end result.','rows':diagnostic})
            del placement,selectors;torch.cuda.empty_cache()
        if args.validation_only:
            write(ROOT/'results'/f'fold{fold}_validation_only.json',{'purpose':'Inner validation only; no outer evaluation performed','thresholds':thresholds});continue
        for condition in ['audio','multimodal']:
            for sid in split['test']:
                rows=[r for r in test if r['song_id']==sid];path=ROOT/'results/generated_ssc'/condition/f'{sid}.ssc';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(ssc_text(corpus.songs[sid],rows,allpred[condition],corpus.features[sid],condition+'_v3'),encoding='utf8');verified=verify_export(path,sid,rows,allpred[condition]);exports.append({'condition':condition,'song_id':sid,'path':str(path.relative_to(ROOT)),**verified,'sha256':sha(path)})
        with gzip.open(ROOT/'results'/f'fold{fold}_predicted_events.json.gz','wt',encoding='utf8') as f:json.dump(allpred,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        write(target,safe({'fold':fold,'signature':signature,'thresholds':thresholds,'rows':records,'exports':exports,'audio_donors':donors}));summarize()
    if not args.validation_only:summarize()
if __name__=='__main__':main()
