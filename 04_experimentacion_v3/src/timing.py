import numpy as np
def pick_peaks(prob,times,threshold,nms=.06):
    c=(prob>=threshold).copy();c[1:]&=prob[1:]>=prob[:-1];c[:-1]&=prob[:-1]>=prob[1:]
    ix=np.flatnonzero(c);ix=ix[np.argsort(-prob[ix],kind='stable')];blocked=np.zeros(len(prob),bool);chosen=[]
    for i in ix:
        if blocked[i]:continue
        chosen.append(int(i));lo=np.searchsorted(times,times[i]-nms);hi=np.searchsorted(times,times[i]+nms,side='right');blocked[lo:hi]=True
    return np.array(sorted(chosen),dtype=int)
def time_f1(pred,truth,tolerance=.05):
    i=j=tp=0
    while i<len(pred) and j<len(truth):
        delta=pred[i]-truth[j]
        if delta < -tolerance:i+=1
        elif delta > tolerance:j+=1
        else:tp+=1;i+=1;j+=1
    return 2*tp/max(1,len(pred)+len(truth))
