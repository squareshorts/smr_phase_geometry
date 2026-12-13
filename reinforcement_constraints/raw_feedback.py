"""Reconstruct gate counts from the authorized, originally selected BrainAvatar minutes.
Private file names, original timestamps and participant maps are excluded. The
manifest supplies selected-minute correspondence established from the recording logs.
"""
from pathlib import Path
import argparse, hashlib, re, datetime as dt
import numpy as np,pandas as pd
from scipy.ndimage import uniform_filter1d
from reproduce import sampled_gate,pattern_counts,STATE_COLUMNS,gate_analysis,reward_models
def parse_log(path):
    t=path.read_text(errors='replace'); ev=[]
    for m in re.finditer(r'^BEGIN_(BASELINE|TRAINING)\s+(\d+)\s+DATE (.+)$',t,re.M):
        ts=dt.datetime.strptime(m[3].strip(),'%A %B %d %H:%M:%S %Y'); tail=t[m.end():]; block=tail.split('END_PARMS',1)[0]
        def line(k):
            z=re.search(r'^'+k+r':\s*(.+)$',block,re.M);return z[1].strip() if z else ''
        ev.append(dict(kind=m[1],block=int(m[2]),time=ts,threshold=line('THRS01'),electrode=line('ELEC'),reward=line('RWDSMPS'),freqlo=line('FRLO01'),freqhi=line('FRHI01')))
    return ev

def parse_bsm(path):
 t=path.read_text(errors='replace'); events=list(re.finditer(r'^BEGIN_(BASELINE|TRAINING)\s+(\d+)\s+DATE (.+)$',t,re.M)); ev=parse_log(path); assert len(events)==len(ev)
 marks=list(re.finditer(r'^BEGIN_SUMM (\d+):\s+NPTS:\s*(\d+)\s+DATE (.+)$',t,re.M));lastpos=0;lastcum=0;lasttime=None;out=[];hit_total=0
 for m in marks:
  end=dt.datetime.strptime(m[3].strip(),'%a %b %d %H:%M:%S %Y');prior=[i for i,v in enumerate(events) if v.start()<m.start()];assert prior
  e=ev[prior[-1]];sec=t[m.end():].split('END_SUMM',1)[0];hits=re.findall(r'^HIT:\s+(\d+)\s+(\d+)\s+(\d+)\s*$',t[lastpos:m.start()],re.M);lastpos=m.start();hit_total+=len(hits)
  h=re.search(r'^HITS:\s*(\d+)\s+(\d+)',sec,re.M);cum=int(h[1]) if h else -1;cnt=len(hits);count_ok=bool(h and cum-lastcum==cnt and all(x[0]=='1' for x in hits));lastcum=cum
  gap=(end-lasttime).total_seconds() if lasttime is not None else np.nan;lasttime=end
  if e['kind']!='TRAINING' or int(m[2])!=60:continue
  z=re.search(r'^EVENTVALUEB:\s*(.+)$',sec,re.M);v=np.fromstring(z[1],sep=' ')[:3] if z else np.full(3,np.nan)
  bth=np.fromstring(e['threshold'],sep=' ')[[1,3,5]];dif=float(np.max(abs(v-bth)));arr=np.array([np.fromstring(z,sep='\t') for z in re.findall(r'^EVENTVALSA\.\d+:\s*\d+:\s*(.*)$',sec,re.M)])
  if arr.shape!=(479,6):continue
  arr=arr[40:-40];amp=arr[:,:3];valid=np.isfinite(arr).all() and np.all(amp>=0) and np.all(v>0)
  if not valid:continue
  gate=np.column_stack([amp[:,0]<v[0],amp[:,1]>v[1],amp[:,2]<v[2]]);occ=gate.mean(0);joint=gate.all(1);n4=np.mean(np.convolve(joint.astype(int),np.ones(4,int),'valid')==4);run=np.where(np.diff(np.r_[False,joint,False]))[0].reshape(-1,2);dur=(run[:,1]-run[:,0])/8;dist=dur[(run[:,0]>0)&(run[:,1]<len(joint))]
  # HIT counter times relative to initial baseline. Some clocks/counters have offset/drift; not a sub-second alignment.
  offsets=np.array([int(x[2])/256-(end-ev[0]['time']).total_seconds() for x in hits]);
  vals=dict(block=e['block'],log_minute=int(m[1]),end=end,span=gap,hit_count=cnt,cumulative_hits=cum,count_ok=count_ok,thr_diff=dif,threshold_ok=dif<=.51,reference=e['electrode'],counter_offset_median=np.median(offsets) if len(offsets) else np.nan,counter_offset_min=offsets.min() if len(offsets) else np.nan,counter_offset_max=offsets.max() if len(offsets) else np.nan,reward_mean=arr[:,5].mean(),joint=joint.mean(),gate_excess=joint.mean()-occ.prod(),independent=occ.prod(),joint_four=n4,gate_run_mean=dist.mean() if len(dist) else np.nan,gate_p500=np.mean(dist>=.5) if len(dist) else np.nan)
  for i,k in enumerate(['theta','smr','hibeta']):vals.update({k+'_amp':np.median(amp[:,i]),k+'_thr':v[i],k+'_occ':occ[i],k+'_iqr':np.subtract(*np.quantile(amp[:,i],[.75,.25]))})
  out.append(vals)
 return out


def run(manifest,out):
    M=pd.read_csv(manifest); out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];cor=[]
    for path,S in M.groupby('path'):
        path=Path(path);assert S.sha256.nunique()==1 and hashlib.sha256(path.read_bytes()).hexdigest()==S.sha256.iloc[0]
        t=path.read_text(errors='replace');parsed=parse_bsm(path)
        marks=list(re.finditer(r'^BEGIN_SUMM (\d+):\s+NPTS:\s*(\d+)\s+DATE (.+)$',t,re.M))
        for r in S.itertuples(index=False):
            med=np.array([r.theta_median,r.smr_median,r.hibeta_median]); candidates=[v for v in parsed if v['log_minute']==r.log_minute and v['block']==r.block and np.max(np.abs(np.array([v[k+'_amp'] for k in ('theta','smr','hibeta')])-med))<1e-8]
            assert len(candidates)==1;v=candidates[0];assert v['count_ok'] and v['threshold_ok'];assert v['hit_count']==r.hit_count
            candidates=[m for m in marks if int(m[1])==r.log_minute and int(m[2])==60 and dt.datetime.strptime(m[3].strip(),'%a %b %d %H:%M:%S %Y')==v['end']];assert len(candidates)==1;m=candidates[0]
            sec=t[m.end():].split('END_SUMM',1)[0];a=np.array([np.fromstring(z,sep='\t') for z in re.findall(r'^EVENTVALSA\.\d+:\s*\d+:\s*(.*)$',sec,re.M)]);assert a.shape==(479,6);a=a[:,:3];assert np.max(abs(np.median(a[40:-40],axis=0)-med))<1e-8
            th=np.array([v[k+'_thr'] for k in ('theta','smr','hibeta')]);base=dict(participant=r.participant,day=r.day,period=r.period,session=r.session,minute=r.minute,time_ok=55<=v['span']<=65,hit_count=v['hit_count']);
            for mode,ar,eq in [('primary',a[40:-40],False),('inclusive',a[40:-40],True),('untrimmed',a,False)]:
                g=sampled_gate(ar,th,eq)
                for k in (1,2,4,8):rows.append({**base,'mode':mode,'k':k,**dict(zip(STATE_COLUMNS,pattern_counts(g,k)))})
            y=np.log(np.maximum(a[40:-40],1e-6));yr=y-uniform_filter1d(y,size=41,axis=0,mode='nearest');q={}
            for i,j,n in [(0,1,'theta_smr'),(1,2,'smr_hibeta'),(0,2,'theta_hibeta')]:q[n+'_r']=np.corrcoef(y[:,i],y[:,j])[0,1];q[n+'_fast_r']=np.corrcoef(yr[20:-20,i],yr[20:-20,j])[0,1]
            cor.append({**base,**q})
    K=pd.DataFrame(rows);K.to_csv(out/'gate_counts.csv.gz',index=False);F,P,T=gate_analysis(K);P.to_csv(out/'participant_decomposition.csv',index=False);T.to_csv(out/'decomposition_inference.csv',index=False);reward_models(F).to_csv(out/'lopo_rewards.csv',index=False);pd.DataFrame(cor).drop(columns=['minute','time_ok','hit_count']).groupby(['participant','day','period','session']).mean().reset_index().to_csv(out/'feedback_correlation_sessions.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();run(a.manifest,a.out)
