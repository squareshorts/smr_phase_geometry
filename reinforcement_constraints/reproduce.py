"""Reproduce manuscript statistics from observed, de-identified derived data.
No raw EEG, controller amplitudes, subject crosswalks or synthetic records.
"""
from pathlib import Path
import argparse, itertools
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
BANDS=['theta','smr','hibeta']
STATES=np.array(list(itertools.product([0,1],repeat=3)),dtype=float)
STATE_COLUMNS=['n'+''.join(map(str,row.astype(int))) for row in STATES]
SCALP=pd.read_csv(DATA/'raw_local_weights.csv',index_col=0).index.tolist()
METRICS=['theta_smr','smr_hibeta','theta_hibeta','recorded_marginals','equal_marginals']


def signed_p(x):
    """Exact two-sided participant sign-flip probability, meet in the middle."""
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    if not n: return np.nan
    def sums(z):
        a=np.array([0.])
        for q in z: a=np.r_[a-q,a+q]
        return a
    a=sums(x[:n//2]); b=np.sort(sums(x[n//2:])); t=abs(x.sum())
    tol=1e-10*max(1,t)
    if t<=tol: return 1.
    return (np.searchsorted(b,-t+tol-a,side='right').sum()+
            (len(b)-np.searchsorted(b,t-tol-a,side='left')).sum())/(2**n)


def infer(v):
    x=np.asarray(v,float); x=x[np.isfinite(x)]; n=len(x)
    m=x.mean() if n else np.nan
    h=stats.t.ppf(.975,n-1)*stats.sem(x) if n>1 else np.nan
    return dict(n=n,mean=m,lo=m-h,hi=m+h,p=signed_p(x),
                positive=int((x>0).sum()),negative=int((x<0).sum()))


def holm(p):
    p=np.asarray(p,float); order=np.argsort(p)
    q=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]); out=np.empty(len(p)); out[order]=np.minimum(q,1)
    return out


def sampled_gate(amplitudes,thresholds,inclusive=False):
    """Criterion ordering theta inhibition, SMR enhancement, high-beta inhibition."""
    a=np.asarray(amplitudes,float); t=np.asarray(thresholds,float)
    if a.ndim!=2 or a.shape[1]!=3 or t.shape!=(3,): raise ValueError('Expected n-by-3 amplitudes and three thresholds')
    if inclusive: return np.column_stack([a[:,0]<=t[0],a[:,1]>=t[1],a[:,2]<=t[2]])
    return np.column_stack([a[:,0]<t[0],a[:,1]>t[1],a[:,2]<t[2]])


def pattern_counts(g,k):
    """Apply consecutive-sample AND within each observed minute; never cross a boundary."""
    g=np.asarray(g,bool)
    if not 1<=k<=len(g): raise ValueError('Invalid window length')
    w=np.lib.stride_tricks.sliding_window_view(g,k,axis=0).all(axis=2)
    return np.bincount(w@np.array([4,2,1]),minlength=8)


def features_from_counts(counts):
    a=np.atleast_2d(np.asarray(counts,float))
    if a.shape[1]!=8 or np.any(a<0) or np.any(a.sum(1)<=0): raise ValueError('Invalid state counts')
    q=a/a.sum(1,keepdims=True); mu=q@STATES; joint=q[:,7]; independent=mu.prod(1)
    c=STATES[None,:,:]-mu[:,None,:]
    cov=np.einsum('ni,nij,nik->njk',q,c,c)
    terms=np.column_stack([mu[:,2]*cov[:,0,1],mu[:,0]*cov[:,1,2],mu[:,1]*cov[:,0,2],np.sum(q*np.prod(c,axis=2),axis=1)])
    fail=1-STATES; shares=q@(fail/np.maximum(1,fail.sum(1,keepdims=True)))
    exclusive=q@((fail.sum(1,keepdims=True)==1)*fail)
    assert np.allclose(joint-independent,terms.sum(1),atol=1e-12,rtol=0)
    assert np.allclose(1-joint,shares.sum(1),atol=1e-12,rtol=0)
    z=pd.DataFrame(dict(joint=joint,independent=independent,excess=joint-independent,
                        theta_smr=terms[:,0],smr_hibeta=terms[:,1],theta_hibeta=terms[:,2],third=terms[:,3]))
    for i,b in enumerate(BANDS):
        z[b+'_occ']=mu[:,i]; z[b+'_share']=shares[:,i]; z[b+'_exclusive']=exclusive[:,i]
    return z


def gate_analysis(counts):
    K=counts.copy().reset_index(drop=True)
    assert np.array_equal(K[STATE_COLUMNS].sum(1).to_numpy(),np.where(K['mode']=='untrimmed',479,399)-K.k+1)
    F=pd.concat([K.drop(columns=STATE_COLUMNS),features_from_counts(K[STATE_COLUMNS])],axis=1)
    cols=list(features_from_counts(K[STATE_COLUMNS].iloc[:1]).columns)
    S=[]; T=[]
    for mode,a in F.groupby('mode'):
        for timing in (False,True):
            b=a[a.time_ok] if timing else a
            pp=b.groupby(['participant','session','k'])[cols].mean().groupby(['participant','k']).mean().reset_index()
            pp['mode']=mode; pp['timing']=timing; S.append(pp)
            for k,v in pp.groupby('k'):
                for col in cols: T.append(dict(mode=mode,timing=timing,k=k,metric=col,**infer(v[col])))
            w=pp.pivot(index='participant',columns='k',values='excess')
            T.append(dict(mode=mode,timing=timing,k=4,metric='excess4_minus_excess1',**infer(w[4]-w[1])))
    return F,pd.concat(S,ignore_index=True),pd.DataFrame(T)


def reward_models(F):
    keys=['participant','day','period','session','minute','time_ok','hit_count','mode']
    M=F.query("mode=='primary' and k==1").merge(F.query("mode=='primary' and k==4"),on=keys,suffixes=('_1','_4'),validate='one_to_one')
    models={'mean_only':[],'marginal_occupancies':['theta_occ_1','smr_occ_1','hibeta_occ_1'],
            'independent_1':['independent_1'],'joint_1':['joint_1'],'independent_4':['independent_4'],'joint_4':['joint_4'],
            'independent_both':['independent_1','independent_4'],'joint_both':['joint_1','joint_4'],
            'joint4_plus_marginal':['joint_4','theta_occ_1','smr_occ_1','hibeta_occ_1']}
    rows=[]
    for timing in (False,True):
        A=M[M.time_ok] if timing else M
        for p in A.participant.unique():
            tr=A[A.participant!=p]; te=A[A.participant==p]; y=te.hit_count.to_numpy(); yt=tr.hit_count.to_numpy()
            w=1/tr.groupby(['participant','session']).hit_count.transform('size').to_numpy()
            for name,cols in models.items():
                yh=np.maximum(0,LinearRegression().fit(tr[cols],yt,sample_weight=w).predict(te[cols])) if cols else np.full(len(te),np.average(yt,weights=w))
                z=te[['session']].copy(); z['se']=(yh-y)**2; z['ae']=abs(yh-y); z['bias']=yh-y
                v=z.groupby('session')[['se','ae','bias']].mean().mean()
                rows.append(dict(timing=timing,participant=p,model=name,mse=v.se,mae=v.ae,bias=v.bias,r=np.corrcoef(y,yh)[0,1] if np.std(yh)>1e-8 else np.nan,n=len(te)))
    return pd.DataFrame(rows)


def spatial_contrasts(u):
    u=u.reindex(columns=SCALP)
    u['C3_minus_occ']=u.C3-u[['O1','O2']].mean(1,skipna=False)
    u['central_minus_occ']=u[['C3','C4','Cz']].mean(1,skipna=False)-u[['O1','O2']].mean(1,skipna=False)
    u['whole_head']=u[SCALP].mean(1,skipna=False)
    return u


def waveform_inference(S):
    rows=[]; part=[]
    for (ref,mode),a in S.groupby(['ref','mode']):
        for metric in METRICS:
            u=spatial_contrasts(a.pivot(index=['participant','day'],columns='channel',values=metric))
            for ch in u:
                v=u[ch].unstack().dropna().mean(1)
                q=infer(v)
                # Match original reporting convention for absent/single-subject results.
                if len(v)<2: q.update(lo=np.nan,hi=np.nan,p=np.nan)
                elif np.std(v)==0:q.update(lo=np.nan,hi=np.nan)
                rows.append(dict(ref=ref,mode=mode,channel=ch,metric=metric,**q))
                part.extend(dict(ref=ref,mode=mode,channel=ch,metric=metric,participant=p,value=x) for p,x in v.items())
    return pd.DataFrame(rows),pd.DataFrame(part)


def historical_inference(A):
    rows=[]; part=[]; keys=['cohort','condition','ref','cut','mode']
    for key,a in A.groupby(keys):
        for metric in METRICS:
            u=spatial_contrasts(a.pivot(index='participant',columns='channel',values=metric))
            for ch in u:
                v=u[ch].dropna(); d=dict(zip(keys,key))
                rows.append({**d,'metric':metric,'channel':ch,**infer(v)})
                part.extend({**d,'metric':metric,'channel':ch,'participant':p,'value':x} for p,x in v.items())
    R=pd.DataFrame(rows)
    pri=R.query("cohort=='historical' and condition=='OA' and ref=='local' and cut==150 and mode=='adjusted' and channel=='C3' and metric in ['smr_hibeta','recorded_marginals']").copy()
    assert len(pri)==2; pri['p_holm']=holm(pri.p)
    return R,pd.DataFrame(part),pri


def compare(actual,expected,keys,cols,tol=1e-9,subset=None):
    # Some unused rows (e.g. empty waveform combinations) may differ by reporting convention.
    a=actual.set_index(keys); e=expected.set_index(keys)
    assert a.index.is_unique and e.index.is_unique
    if subset is not None:e=e.loc[subset(e)]
    a=a.reindex(e.index)
    errors=[]
    for col in cols:
        v=a[col].to_numpy(float); w=e[col].to_numpy(float)
        assert np.array_equal(np.isnan(v),np.isnan(w)),(col,'nan mismatch')
        err=np.max(np.abs(v[np.isfinite(w)]-w[np.isfinite(w)]),initial=0)
        assert err<tol,(col,err)
        errors.append(float(err))
    return len(e),max(errors,default=0)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=ROOT/'reproduced'); args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    K=pd.read_csv(DATA/'gate_counts.csv.gz'); F,P,T=gate_analysis(K)
    A=F.query("mode=='primary' and k==1")
    assert len(F)==2551*12 and len(A)==2551 and A.hit_count.sum()==120199 and A.groupby(['participant','session']).ngroups==64
    checks=[]
    checks.append(('gate inference',*compare(T,pd.read_csv(DATA/'decomposition_inference.csv'),['mode','timing','k','metric'],['n','mean','lo','hi','p','positive'])))
    R=reward_models(F); checks.append(('held-out reward models',*compare(R,pd.read_csv(DATA/'lopo_rewards.csv'),['timing','participant','model'],['n','mse','mae','bias','r'])))
    W,WP=waveform_inference(pd.read_csv(DATA/'waveform_day.csv.gz'))
    checks.append(('waveform inference',*compare(W,pd.read_csv(DATA/'raw_gate_inference.csv'),['ref','mode','channel','metric'],['n','mean','lo','hi','p','positive'],subset=lambda x:x.n>=2)))
    # All historical endpoint and filter results are reconstructed from participant/site means.
    for label in ('hp05','hp1'):
        H,HP,primary=historical_inference(pd.read_csv(DATA/f'historical_{label}_participant_site.csv.gz'))
        keys=['cohort','condition','ref','cut','mode','metric','channel']
        checks.append((label+' historical primary',*compare(primary,pd.read_csv(DATA/f'historical_{label}_primary.csv'),keys,['n','mean','lo','hi','p','p_holm','positive','negative'])))
        # Validate all group means and CIs. The sign-flip tolerance is matched to the source routine.
        checks.append((label+' historical inference',*compare(H,pd.read_csv(DATA/f'historical_{label}_inference.csv'),keys,['n','mean','lo','hi','p'])))
        H.to_csv(args.out/f'historical_{label}_inference.csv',index=False);primary.to_csv(args.out/f'historical_{label}_primary.csv',index=False)
    for name,a in [('participant_decomposition',P),('decomposition_inference',T),('lopo_rewards',R),('raw_gate_inference',W),('raw_gate_participants',WP)]:a.to_csv(args.out/(name+'.csv'),index=False)
    # Original day contrasts and feedback amplitude correlation averages.
    J=A.groupby(['participant','day','period'])[['joint','hit_count']].mean().groupby(['participant','day']).mean().unstack('day')
    C=pd.read_csv(DATA/'feedback_correlation_sessions.csv'); C=C.groupby('participant').mean(numeric_only=True)
    z={k:infer(J[(k,4)]-J[(k,1)]) for k in ('joint','hit_count')}
    print('Day 4 minus day 1:',z);print('Feedback amplitude correlations:',C[[c for c in C if c.endswith('_r')]].mean().to_dict())
    b=T.query("mode=='primary' and not timing and k==4").set_index('metric')['mean'];shares=np.array([b[x+'_share'] for x in BANDS]);print('Relative failure shares:',dict(zip(BANDS,shares/shares.sum())))
    V=pd.DataFrame(checks,columns=['check','rows','max_abs_error']);V.to_csv(args.out/'verification.csv',index=False);print(V.to_string(index=False));print('PUBLIC DERIVED RESULT VERIFICATION PASSED')

if __name__=='__main__':main()
