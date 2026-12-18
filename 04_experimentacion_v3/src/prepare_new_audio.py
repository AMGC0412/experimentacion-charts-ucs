"""Audio-only inference frontend. Automatic beat tracking is exploratory on new songs."""
import os,argparse
from pathlib import Path
from common import ROOT,read,write,sha
cache=ROOT/'tmp/numba_cache';cache.mkdir(parents=True,exist_ok=True);os.environ['NUMBA_CACHE_DIR']=str(cache)
import numpy as np
import librosa
def beat_grid(beats,duration):
    b=np.unique(np.array(beats,dtype=float));b=b[np.isfinite(b)&(b>=0)&(b<duration)]
    if len(b)<8:raise ValueError('Fewer than eight audio-derived beats')
    step=float(np.median(np.diff(b)))
    if not .2<=step<=2:raise ValueError('Invalid audio-derived tempo')
    while b[0]>0:b=np.r_[b[0]-step,b]
    while b[-1]<duration:b=np.r_[b,b[-1]+step]
    frac=np.arange(48)/48
    t=(b[:-1,None]+np.diff(b)[:,None]*frac).reshape(-1)
    bp=(np.arange(len(b)-1)[:,None]+frac).reshape(-1)
    keep=(t>=0)&(t<=duration)
    return t[keep].astype('float32'),bp[keep].astype('float32')

def interpolate(ts,x,t):
    return np.column_stack([np.interp(t,ts,x[:,i],left=0,right=0) for i in range(x.shape[1])]).astype('float32')

def audio_features(path):
    import librosa
    sr=22050;hop=220;nfft=2048
    y,_=librosa.load(str(path),sr=sr,mono=True)
    power=np.abs(librosa.stft(y,n_fft=nfft,hop_length=hop,center=True)).astype('float32')**2
    mel=librosa.filters.mel(sr=sr,n_fft=nfft,n_mels=80,fmin=30.,fmax=sr/2)@power
    rms=librosa.feature.rms(y=y,frame_length=nfft,hop_length=hop)[0]
    delta=np.maximum(np.diff(np.log1p(power),axis=1),0)
    flux=np.r_[0,delta.mean(0)];low=np.r_[0,delta[:len(delta)//3].mean(0)];high=np.r_[0,delta[2*len(delta)//3:].mean(0)]
    n=min(len(rms),mel.shape[1],len(flux))
    features=np.column_stack([10*np.log10(np.maximum(mel[:,:n],1e-10)).T,rms[:n],flux[:n],low[:n],high[:n]]).astype('float32')
    if not np.isfinite(features).all():raise ValueError('Nonfinite audio features')
    return np.arange(n)*hop/sr,features,len(y)/sr
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--audio',type=Path,required=True);parser.add_argument('--beats-json',type=Path);parser.add_argument('--output',type=Path,default=ROOT/'outputs/new_audio');args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
 y,sr=librosa.load(args.audio,sr=22050,mono=True);duration=len(y)/sr
 if args.beats_json:beats=np.asarray(read(args.beats_json)['beats_seconds']);origin='Supplied audio-derived beat times; user must not supply chart-reference timing'
 else:
  tempo,beatframes=librosa.beat.beat_track(y=y,sr=sr,hop_length=220);beats=librosa.frames_to_time(beatframes,sr=sr,hop_length=220);origin='Automatic librosa.beat.beat_track; new-song frontend not separately validated'
 times,phase=beat_grid(beats,duration);parts=[]
 for nfft in [512,1024,2048]:
  power=np.abs(librosa.stft(y,n_fft=nfft,hop_length=220))**2;mel=librosa.filters.mel(sr=sr,n_fft=nfft,n_mels=80,fmin=30)@power;log=10*np.log10(np.maximum(mel,1e-10));ts=np.arange(log.shape[1])*220/sr;parts.append(np.column_stack([np.interp(times,ts,v,left=v[0],right=v[-1]) for v in log]))
 aux_time,aux,_=audio_features(args.audio);parts.append(interpolate(aux_time,aux[:,80:],times));audio=np.concatenate(parts,axis=1).astype('float32')
 rate=np.gradient(phase.astype(float),times.astype(float));rhythm=np.column_stack([*[v for scale in [1.,2.,4.,.5,.25] for v in [np.sin(2*np.pi*phase*scale),np.cos(2*np.pi*phase*scale)]],rate/4,times/max(1,times[-1])]).astype('float32')
 assert np.isfinite(audio).all() and audio.shape[1]==244 and np.isfinite(rhythm).all();path=args.output/'features.npz';np.savez_compressed(path,audio=audio,pose=np.zeros((len(times),127),'float32'),rhythm=rhythm,times=times,beats=phase)
 write(args.output/'source.json',{'song_id':'NEW_AUDIO','title':args.audio.stem,'artist':'Unknown','audio_path':str(args.audio.resolve()),'audio_sha256':sha(args.audio),'feature_path':str(path.resolve()),'feature_sha256':sha(path),'duration_s':duration,'pose_available':False,'beat_source':origin,'ground_truth_used':False});print(args.output/'source.json')
if __name__=='__main__':main()
