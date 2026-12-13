"""Waveform feature extraction from authorized, preselected EEG intervals.
The private file/participant correspondence is intentionally not distributed.
Use an authorized CSV manifest as documented in README.md; no source identifiers
are embedded in this script. Historical and BrainAvatar data use the same 2-s
spectral estimator and the original recording-specific preprocessing.
"""
from pathlib import Path
import argparse, hashlib
import numpy as np
import pandas as pd
from scipy import signal
from reproduce import SCALP, METRICS, waveform_inference, historical_inference
ROOT=Path(__file__).resolve().parent

def read_edf(path):
    b=Path(path).read_bytes(); h=b[:256]; n=int(h[252:256]); hs=int(h[184:192]); v=b[256:hs]; dur=float(h[244:252]); nr=int(h[236:244])
    def fld(pos,w):return [v[pos*n+i*w:pos*n+(i+1)*w].decode('latin1').strip() for i in range(n)]
    labs=fld(0,16); ns=np.array(fld(216,8),int); raw=np.frombuffer(b[hs:],dtype='<i2'); assert raw.size%ns.sum()==0; nr2=raw.size//ns.sum(); assert nr in (-1,nr2)
    normal={lab.replace(' ','').lower():i for i,lab in enumerate(labs)}
    idx=[normal.get(('EEG'+c+'-Pz').lower()) for c in SCALP]; assert all(i is not None for i in idx[:-1]); present=[i for i in idx if i is not None]
    fs=int(ns[present[0]]/dur); assert fs in (256,300) and np.all(ns[present]==fs*dur); assert all(fld(96,8)[i]=='uV' for i in present)
    offsets=np.r_[0,np.cumsum(ns)]; x=raw.reshape(nr2,ns.sum()); z=np.stack([x[:,offsets[i]:offsets[i+1]].reshape(-1) for i in present],axis=1).astype(float)
    pmn,pmx,dmn,dmx=[np.array(fld(i,8),float)[present] for i in [104,112,120,128]]; assert np.all(dmx>dmn); z=(z-dmn)*(pmx-pmn)/(dmx-dmn)+pmn
    if idx[-1] is None:z=np.c_[z,np.zeros(len(z))]
    else:assert np.std(z[:,-1])<.2
    return z,fs

def features(x,fs,W,lim=180,cuts=(150,100,200)):
 N=2*fs;n0=min(len(x)//N,lim//2);y=x[:n0*N].reshape(n0,N,len(SCALP));ptp=np.ptp(y,axis=1);flat=ptp<.5;flat[:,18]=False
 f=np.fft.rfftfreq(N,1/fs);off=((f>=2)&(f<=3))|((f>=8)&(f<=11))|((f>=16)&(f<=19))|((f>=32)&(f<=45));X=np.c_[np.ones(off.sum()),np.log(f[off])];pinv=np.linalg.pinv(X);taper=signal.windows.hann(N,sym=False);nbr=[np.flatnonzero(row>0) for row in W]
 for ref,z in [('local',y-y@W.T),('car',y-y.mean(2,keepdims=True))]:
  q=np.ptp(z,axis=1);ft=np.fft.rfft(signal.detrend(z,axis=1,type='linear')*taper[None,:,None],axis=1);ps=np.abs(ft)**2;lg=np.log(np.maximum(ps,1e-16));offfit=np.einsum('if,nfc->nic',pinv,lg[:,off,:]);bp=np.stack([np.log(np.maximum(ps[:,(f>=a)&(f<=b),:].mean(1),1e-16)) for a,b in [(4,7),(12,15),(20,30)]],axis=1);hf=lg[:,(f>=32)&(f<=45),:].mean(1)
  for cut in cuts:
   clean=(q>=.5)&(q<=cut);orig=(ptp<=cut)&~flat
   if ref=='local':
    for j,nb in enumerate(nbr):clean[:,j]&=orig[:,[j,*nb]].all(1)
   else:clean&=orig.all(1)[:,None]
   for a0 in range(0,n0-19,30):
    ix=np.arange(a0,min(a0+30,n0))
    for j,ch in enumerate(SCALP):
     i=ix[clean[ix,j]];qc=dict(ref=ref,cut=cut,channel=ch,minute=a0//30+1,n=len(i),candidate=len(ix));out=[]
     if len(i)>=20:
      Y=bp[i,:,j];cov=np.c_[np.ones(len(i)),offfit[i,:,j],hf[i,j],np.log(q[i,j])];Z=Y-cov@np.linalg.lstsq(cov,Y,rcond=None)[0]
      for mode,v in [('raw',Y),('adjusted',Z)]:
       if np.min(np.std(v,axis=0))<1e-8:continue
       cor=np.corrcoef(v.T);d={**qc,'mode':mode,'theta_smr':cor[0,1],'smr_hibeta':cor[1,2],'theta_hibeta':cor[0,2]}
       for lab,rate in [('recorded_marginals',[.8511,.7803,.9621]),('equal_marginals',[.8,.8,.8])]:
        rank=np.argsort(np.argsort(v,axis=0,kind='stable'),axis=0,kind='stable');nn=np.rint(len(i)*np.array(rate)).astype(int);g=np.c_[rank[:,0]<nn[0],rank[:,1]>=len(i)-nn[1],rank[:,2]<nn[2]];d[lab]=g.all(1).mean()-g.mean(0).prod()
       out.append(d)
     yield qc,out


def run(manifest,out,hp=.5,lp=45):
    M=pd.read_csv(manifest); out=Path(out);out.mkdir(parents=True,exist_ok=True)
    W=pd.read_csv(ROOT/'data/raw_local_weights.csv',index_col=0).loc[SCALP,SCALP].to_numpy();assert np.allclose(W.sum(1),1)
    rows=[];quality=[]
    for r in M.itertuples(index=False):
        path=Path(r.path); assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
        x,fs=read_edf(path)
        training=r.cohort=='training'
        if not training and hp>0:
            sos=signal.butter(4,[hp,lp],btype='bandpass',fs=fs,output='sos') if lp>0 else signal.butter(4,hp,btype='highpass',fs=fs,output='sos')
            x=signal.sosfiltfilt(sos,x,axis=0)
        a=int(r.start_sample);b=int(r.stop_sample);assert 0<=a<b<=len(x);x=x[a:b]
        # Independent blocks: each manifest row identifies one continuous source interval.
        if training:assert fs==256
        else:assert fs==300
        for q,z in features(x,fs,W,lim=len(x)//fs,cuts=(150,) if training else (150,100,200)):
            base=dict(cohort=r.cohort,participant=r.participant,condition=r.condition)
            quality.append({**base,**q});rows.extend({**base,**v} for v in z)
    D=pd.DataFrame(rows);Q=pd.DataFrame(quality);D.to_csv(out/'minute_metrics.csv',index=False);Q.to_csv(out/'qc.csv',index=False)
    T=D.query("cohort=='training'").copy(); H=D.query("cohort!='training'").copy()
    if len(T):
        T['day']=T.condition.astype(int);keys=['participant','day','ref','channel','mode'];g=T.groupby(keys);S=g[METRICS].mean();S=S[g.size()>=10].reset_index();S.to_csv(out/'waveform_day.csv',index=False);I,P=waveform_inference(S);I.to_csv(out/'raw_gate_inference.csv',index=False);P.to_csv(out/'raw_gate_participants.csv',index=False)
    if len(H):
        keys=['cohort','condition','participant','ref','cut','channel','mode'];g=H.groupby(keys);S=g[METRICS].mean().join(g.size().rename('n_minutes'));S=S[S.n_minutes>=2].reset_index();S.to_csv(out/'participant_site_metrics.csv',index=False);I,P,primary=historical_inference(S);I.to_csv(out/'historical_inference.csv',index=False);P.to_csv(out/'historical_participant_contrasts.csv',index=False);primary.to_csv(out/'historical_primary.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--hp',type=float,default=.5);p.add_argument('--lp',type=float,default=45);a=p.parse_args();run(a.manifest,a.out,a.hp,a.lp)
