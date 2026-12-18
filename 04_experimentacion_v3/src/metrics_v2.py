"""Maximum-cardinality temporal matching and label-free constrained decoding."""
from collections import defaultdict
import numpy as np

def match_times(pred,truth,tolerance,require_lane=True):
    # Earliest feasible pair is maximum cardinality for sorted 1D intervals.
    pairs=[];lanes=range(5) if require_lane else [None]
    for lane in lanes:
        pp=sorted([i for i,e in enumerate(pred) if lane is None or e['lane']==lane],key=lambda i:pred[i]['time'])
        gg=sorted([i for i,e in enumerate(truth) if lane is None or e['lane']==lane],key=lambda i:truth[i]['time'])
        i=j=0
        while i<len(pp) and j<len(gg):
            delta=pred[pp[i]]['time']-truth[gg[j]]['time']
            if delta < -tolerance:i+=1
            elif delta > tolerance:j+=1
            else:pairs.append((pp[i],gg[j]));i+=1;j+=1
    return pairs

def f1(tp,n_pred,n_true):
    return 2*tp/(n_pred+n_true) if n_pred+n_true else 0.

def decode(outputs,times,threshold,config):
    """No target labels, masks or target event counts accepted by this API."""
    prob=outputs['event'];candidate=prob>=threshold
    candidate[1:]&=prob[1:]>=prob[:-1];candidate[:-1]&=prob[:-1]>=prob[1:]
    ix=np.flatnonzero(candidate);ix=ix[np.argsort(-prob[ix],kind='stable')]
    blocked=np.zeros(len(times),bool);chosen=[]
    for i in ix:
        if blocked[i]:continue
        chosen.append(int(i));lo=np.searchsorted(times,times[i]-config['nms_seconds']);hi=np.searchsorted(times,times[i]+config['nms_seconds'],side='right');blocked[lo:hi]=True
    active={};last_tail={};events=[];suppressed=0
    for i in sorted(chosen):
        t=float(times[i]);active={lane:end for lane,end in active.items() if end>t+1e-6}
        desired=1+int(np.argmax(outputs['count'][i]));available=max(0,config['maximum_simultaneous_contacts']-len(active))
        lanes=[int(p) for p in np.argsort(-outputs['panel'][i],kind='stable') if int(p) not in active and t>last_tail.get(int(p),-1)+1e-6][:min(desired,available)]
        suppressed+=desired-len(lanes)
        for lane in lanes:
            ishold=bool(outputs['hold'][i,lane]>=config['hold_threshold'])
            end=None
            if ishold:
                length=min(config['maximum_hold_seconds'],float(np.expm1(np.clip(outputs['length'][i,lane],0,4))))
                end=min(float(times[-1]),t+length)
                j=int(np.searchsorted(times,end));j=min(j,len(times)-1);end=float(times[j])
                if end-t<.08:ishold=False;end=None
                else:active[lane]=end;last_tail[lane]=end
            events.append({'time':t,'index':i,'lane':lane,'hold':ishold,'end':end,'confidence':float(prob[i])})
    return events,{'suppressed_contacts':suppressed,'peak_slots':len(chosen)}

def score(pred,truth):
    result={'predicted_onsets':len(pred),'reference_onsets':len(truth),'density_ratio':len(pred)/max(1,len(truth))}
    for ms in [50,25]:
        pairs=match_times(pred,truth,ms/1000,True)
        result[f'onset_panel_f1_{ms}ms']=f1(len(pairs),len(pred),len(truth))
        result[f'onset_panel_precision_{ms}ms']=len(pairs)/max(1,len(pred));result[f'onset_panel_recall_{ms}ms']=len(pairs)/max(1,len(truth))
        pt=[{'time':t,'lane':0} for t in sorted({e['time'] for e in pred})];gt=[{'time':t,'lane':0} for t in sorted({e['time'] for e in truth})]
        result[f'onset_time_f1_{ms}ms']=f1(len(match_times(pt,gt,ms/1000,False)),len(pt),len(gt))
        ph=[e for e in pred if e['hold']];gh=[e for e in truth if e['hold']]
        result[f'hold_head_f1_{ms}ms']=f1(len(match_times(ph,gh,ms/1000,True)),len(ph),len(gh))
        if ms==50:
            result['type_accuracy_at_matches']=sum(pred[i]['hold']==truth[j]['hold'] for i,j in pairs)/max(1,len(pairs))
            duration=[abs((pred[i]['end']-pred[i]['time'])-(truth[j]['end']-truth[j]['time'])) for i,j in pairs if pred[i]['hold'] and truth[j]['hold'] and pred[i]['end'] is not None and truth[j]['end'] is not None]
            result['hold_duration_mae_s']=float(np.mean(duration)) if duration else None;result['matched_holds_with_duration']=len(duration)
    return result

def contact_violations(events,limit=2):
    ends={};bad=0
    groups=defaultdict(list)
    for e in events:groups[e['time']].append(e)
    for t,notes in sorted(groups.items()):
        ends={l:e for l,e in ends.items() if e>t+1e-6}
        if len(set(ends)|{e['lane'] for e in notes})>limit:bad+=1
        if any(e['lane'] in ends for e in notes):bad+=1
        for e in notes:
            if e['hold'] and e['end'] is not None:ends[e['lane']]=e['end']
    return bad
