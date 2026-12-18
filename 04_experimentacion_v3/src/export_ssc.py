from pathlib import Path
import numpy as np
from ssc_parser import parse_ssc

def ssc_text(song,rows,predictions,features,condition):
    times=features['times'];beats=features['beats'];lo=int(np.floor(beats[0]));hi=int(np.ceil(beats[-1]))
    sec_per_beat=float((times[1]-times[0])/(beats[1]-beats[0]));last_spb=float((times[-1]-times[-2])/(beats[-1]-beats[-2]))
    anchors=np.arange(0,hi+2,dtype=float);at=np.interp(anchors,beats,times)
    before=anchors<beats[0];after=anchors>beats[-1];at[before]=times[0]+(anchors[before]-beats[0])*sec_per_beat;at[after]=times[-1]+(anchors[after]-beats[-1])*last_spb
    bpm=','.join(f'{i}={60/dt:.8f}' for i,dt in enumerate(np.diff(at)))
    clean=lambda s:str(s).replace(';','').replace('\n',' ')
    header=f"#TITLE:{clean(song['title'])};\n#ARTIST:{clean(song['artist'])};\n#MUSIC:{Path(song['audio_path']).as_posix()};\n#OFFSET:{-at[0]:.8f};\n#BPMS:{bpm};\n"
    measures=int(np.ceil((hi+1)/4));blocks=[]
    for row in rows:
        symbols={}
        for e in predictions[row['chart_id']]:
            position=int(round(float(np.interp(e['time'],times,beats))*48));lane=e['lane'];end=e.get('end')
            if e['hold'] and end is not None:
                endpos=int(round(float(np.interp(end,times,beats))*48))
                if endpos>position:symbols[(position,lane)]='2';symbols[(endpos,lane)]='3'
                else:symbols[(position,lane)]='1'
            else:symbols[(position,lane)]='1'
        text=[]
        for measure in range(measures):
            lines=[''.join(symbols.get((measure*192+i,p),'0') for p in range(5)) for i in range(192)];text.append('\n'.join(lines))
        blocks.append(f"#NOTEDATA:;\n#CHARTNAME:{condition}_{row['chart_id']};\n#STEPSTYPE:pump-single;\n#DESCRIPTION:{condition};\n#DIFFICULTY:{clean(row['difficulty'])};\n#METER:{int(row['meter'])};\n#NOTES:\n"+',\n'.join(text)+';\n')
    return header+'\n'.join(blocks)

def verify_export(path,sid,rows,predictions):
    parsed=parse_ssc(path,sid,f'{sid}_GEN')
    assert len(parsed)==len(rows),(sid,'chart_count')
    max_error=0.;heads=0;holds=0
    for row,chart in zip(rows,parsed):
        assert chart.timing_status=='ok',(sid,chart.timing_notes)
        actual=[e for e in chart.events if e['note_symbol'] in ('1','2','4')]
        expected=sorted(predictions[row['chart_id']],key=lambda e:(e['time'],e['lane']))
        actual=sorted(actual,key=lambda e:(e['time_s'],e['lane_index']))
        assert len(actual)==len(expected),(row['chart_id'],'head_count',len(actual),len(expected))
        for a,e in zip(actual,expected):
            assert a['lane_index']==e['lane'] and (a['note_symbol'] in ('2','4'))==e['hold']
            error=abs(a['time_s']-e['time']);max_error=max(max_error,error)
            assert error<.002,(row['chart_id'],'time',error)
            if e['hold']:
                error=abs(a['hold_end_time_s']-e['end']);max_error=max(max_error,error);assert error<.002
                holds+=1
        heads+=len(actual)
    return {'charts':len(parsed),'timing_errors':[],'verified_heads':heads,'verified_holds':holds,'maximum_time_error_s':max_error}
