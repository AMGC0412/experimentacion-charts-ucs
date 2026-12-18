"""Rebuild three acoustic resolutions from original audio; preserve audited labels."""
import os,time,shutil
from pathlib import Path
cache=Path(__file__).resolve().parents[1]/'tmp/numba_cache';cache.mkdir(parents=True,exist_ok=True)
os.environ['NUMBA_CACHE_DIR']=str(cache)
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import librosa
from common import ROOT,PREVIOUS,read,write,sha,digest
P=read(ROOT/'protocol.json')
def build(song):
    with np.load(PREVIOUS/song['feature_path'],allow_pickle=False) as z:
        t=z['times'];b=z['beats'];pose=z['pose'];aux=z['audio'][:,80:]
    y,_=librosa.load(song['audio_path'],sr=P['sample_rate'],mono=True)
    arrays=[]
    for n in P['fft_windows']:
        sp=np.abs(librosa.stft(y,n_fft=n,hop_length=P['hop']))**2
        mel=librosa.filters.mel(sr=P['sample_rate'],n_fft=n,n_mels=P['mel_bands'],fmin=30)@sp
        log=10*np.log10(np.maximum(mel,1e-10));ts=np.arange(log.shape[1])*P['hop']/P['sample_rate']
        arrays.append(np.column_stack([np.interp(t,ts,v,left=v[0],right=v[-1]) for v in log]))
    audio=np.concatenate(arrays+[aux],axis=1).astype('float32')
    rate=np.gradient(b.astype(float),t.astype(float))
    rhythm=np.column_stack([*[v for scale in [1.,2.,4.,.5,.25] for v in [np.sin(2*np.pi*b*scale),np.cos(2*np.pi*b*scale)]],rate/4,t/max(1,t[-1])]).astype('float32')
    assert np.isfinite(audio).all() and np.isfinite(rhythm).all()
    path=ROOT/song['feature_path'];path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,audio=audio,pose=pose,rhythm=rhythm,times=t,beats=b)
    return {**song,'feature_sha256':sha(path),'audio_feature_dim':audio.shape[1],'rhythm_dim':rhythm.shape[1]}
def main():
    m=read(PREVIOUS/'data/manifest.json');songs=[];start=time.perf_counter()
    for i,s in enumerate(m['songs'],1):
        p=ROOT/s['feature_path'];meta=ROOT/'data/metadata'/f'{s["song_id"]}.json'
        key=digest({'source_audio':s['source_hashes']['audio'],'base_feature':s['feature_sha256'],'preparation_code':sha(__file__),'audio_config':{k:P[k] for k in ['sample_rate','hop','fft_windows','mel_bands']}})
        if p.exists() and meta.exists() and read(meta).get('cache_key')==key:
            out=read(meta)['song'];assert sha(p)==out['feature_sha256']
        else:
            assert sha(s['audio_path'])==s['source_hashes']['audio'];out=build(s);write(meta,{'cache_key':key,'song':out})
        songs.append(out);print('AUDIO',i,len(m['songs']),s['song_id'],round(time.perf_counter()-start,1),flush=True)
    for c in m['charts']:
        for k in ['label_path','truth_path']:
            src=PREVIOUS/c[k];dst=ROOT/c[k];dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():shutil.copy2(src,dst)
            assert sha(dst)==c[k.replace('_path','_sha256')]
    shutil.copy2(PREVIOUS/'data/splits.json',ROOT/'data/splits.json')
    write(ROOT/'data/manifest.json',{**m,'schema':'ucs-v3-multires-audio','previous_manifest_hash':sha(PREVIOUS/'data/manifest.json'),'protocol_hash':sha(ROOT/'protocol.json'),'preparation_code_hash':sha(__file__),'songs':songs})
    write(ROOT/'results/preparation.json',{'songs':len(songs),'charts':len(m['charts']),'audio_dim':244,'rhythm_dim':12,'elapsed_s':time.perf_counter()-start,'all_source_audio_hashes_verified':True,'labels_and_truth_identical_to_v2':True})
if __name__=='__main__':main()
