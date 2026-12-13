from pathlib import Path
import pandas as pd,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=R/'reproduced';M=R/'figures';M.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':170,'savefig.bbox':'tight'})
C=['#63859b','#23666b','#b2a07a'];P=pd.read_csv(O/'participant_decomposition.csv').query("mode=='primary' and not timing");I=pd.read_csv(O/'decomposition_inference.csv').query("mode=='primary' and not timing");C0=pd.read_csv(R/'data/feedback_correlation_sessions.csv').groupby('participant').mean(numeric_only=True);G=pd.DataFrame({'metric':[c for c in C0 if c.endswith('_r')],'estimate':[C0[c].mean() for c in C0 if c.endswith('_r')]});
fig,axs=plt.subplots(2,2,figsize=(7.5,5.9),constrained_layout=True)
a=axs[0,0];b=['theta','smr','hibeta'];lab=['Theta','SMR','High beta'];occ=[I.query('k==1 and metric==@m')['mean'].iloc[0] for m in [x+'_occ' for x in b]]; a.bar(np.arange(3),100*np.array(occ),color=C,width=.58);a.set_xticks(range(3),lab);a.set_ylim(0,108);a.set_ylabel('Individual occupancy (%)');a.set_title('A  Individual criteria',loc='left',fontweight='bold');
for j,v in enumerate(occ):a.text(j,100*v+2,f'{100*v:.1f}',ha='center',fontsize=9)
a=axs[0,1];ks=[1,2,4,8];
for m,style,color,label in [('joint','o-','#23666b','Observed'),('independent','s--','#74818c','Independence')]:
 s=I[I.metric==m].set_index('k').loc[ks];a.plot(ks,100*s['mean'],style,color=color,label=label);a.fill_between(ks,100*s.lo,100*s.hi,color=color,alpha=.10)
a.set_xticks(ks);a.set_xlabel('Consecutive 8-Hz samples');a.set_ylabel('Joint occupancy (%)');a.legend(frameon=False,fontsize=8);a.set_title('B  Sustained joint regulation',loc='left',fontweight='bold')
a=axs[1,0];s=P[P.k==4].set_index('participant');bot=np.zeros(8)
for j,b0 in enumerate(b):
 v=100*s[b0+'_share'];a.bar(np.arange(8),v,bottom=bot,color=C[j],label=lab[j]);bot+=v
a.set_xticks(range(8),[str(i+1) for i in range(8)]);a.set_xlabel('Participant');a.set_ylabel('Allocated failed windows (pp)');a.legend(frameon=False,fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.05));a.set_ylim(0,64);a.set_title('C  Failure attribution',loc='left',fontweight='bold',pad=15)
a=axs[1,1];s=I.query('k==4').set_index('metric');names=['theta_smr','smr_hibeta','theta_hibeta','third','excess'];labels=['Theta–SMR','SMR–high beta','Theta–high beta','Third order','Net'];v=s.loc[names];a.axvline(0,color='0.6',lw=1);a.errorbar(100*v['mean'],np.arange(5),xerr=[100*(v['mean']-v.lo),100*(v.hi-v['mean'])],fmt='o',color='#23666b',capsize=3);a.set_yticks(range(5),labels);a.invert_yaxis();a.set_xlabel('Contribution (percentage points)');a.set_title('D  Dependence decomposition',loc='left',fontweight='bold');fig.savefig(M/'figure1.pdf');plt.close(fig)
R0=pd.read_csv(O/'raw_gate_inference.csv');R1=pd.read_csv(O/'lopo_rewards.csv').query('not timing');fig,axs=plt.subplots(1,2,figsize=(7.5,3.4),constrained_layout=True)
a=axs[0];metrics=['theta_smr','smr_hibeta','theta_hibeta'];logm=[G.query('metric==@m')['estimate'].iloc[0] for m in [x+'_r' for x in metrics]];x=np.arange(3);a.bar(x-.24,logm,width=.24,color='#62798c',label='Feedback log (n=8)');
for i,(mode,label,col) in enumerate([('raw','Raw EEG (n=7)','#90aeb3'),('adjusted','Adjusted EEG (n=7)','#23666b')]):
 s=R0.query("ref=='local' and channel=='C3' and mode==@mode").set_index('metric').loc[metrics];a.bar(x+i*.24,s['mean'],width=.24,color=col,label=label);a.errorbar(x+i*.24,s['mean'],yerr=[s['mean']-s.lo,s.hi-s['mean']],fmt='none',ecolor='#333333',capsize=2,lw=.9)
a.set_xticks(x,['Theta–\nSMR','SMR–\nhigh beta','Theta–\nhigh beta']);a.axhline(0,color='0.65',lw=.8);a.set_ylabel('Mean within-minute correlation');a.set_title('A  Amplitude covariation',loc='left',fontweight='bold');a.legend(frameon=False,fontsize=7,loc='upper right');a.set_ylim(-.16,.69)
a=axs[1];ms=['mean_only','marginal_occupancies','joint_1','independent_4','joint_4'];ls=['Mean only','Marginals','Joint (1)','Independent (4)','Joint (4)'];q=R1.pivot(index='participant',columns='model',values='mae')[ms];a.plot(np.arange(5),q.T,color='#9ea5a8',alpha=.65,lw=.75);a.plot(np.arange(5),q.mean(),'-o',color='#23666b',lw=2,label='Participant mean');a.set_xticks(range(5),ls,rotation=34,ha='right');a.set_ylabel('Absolute error (HITs/min)');a.set_title('B  Held-out reward estimation',loc='left',fontweight='bold');a.legend(frameon=False,fontsize=8);fig.savefig(M/'figure2.pdf');plt.close(fig)

from matplotlib.patches import Circle,Polygon
from matplotlib.colors import TwoSlopeNorm
D=pd.read_csv(R/'data/waveform_day.csv.gz').query("mode=='adjusted'");chs=list(pd.read_csv(R/'data/raw_local_weights.csv',index_col=0).index); n=D.groupby(['participant','day','ref']).channel.nunique(); good=n[n==19].reset_index().groupby('participant').size();pp=good[good==4].index.tolist();assert len(pp)==5
F=D[D.participant.isin(pp)].groupby(['participant','ref','channel'])['smr_hibeta'].mean().groupby(['ref','channel']).mean().unstack('ref').reindex(chs);F.to_csv(O/'topography_common_support.csv')
pos={'Fp1':(-.34,.84),'Fp2':(.34,.84),'F7':(-.76,.48),'F3':(-.39,.46),'Fz':(0,.50),'F4':(.39,.46),'F8':(.76,.48),'T3':(-.86,0),'C3':(-.43,0),'Cz':(0,0),'C4':(.43,0),'T4':(.86,0),'T5':(-.76,-.48),'P3':(-.39,-.46),'Pz':(0,-.50),'P4':(.39,-.46),'T6':(.76,-.48),'O1':(-.34,-.84),'O2':(.34,-.84)};xy=np.array([pos[c] for c in chs])
fig,axs=plt.subplots(1,2,figsize=(6.7,3.35),constrained_layout=True);mx=max(.15,np.ceil(np.abs(F.to_numpy()).max()*20)/20);norm=TwoSlopeNorm(vmin=-mx,vcenter=0,vmax=mx)
for ax,ref,lab in zip(axs,['local','car'],['A  Local spatial reference','B  Common average']):
 ax.add_patch(Circle((0,0),1,fill=False,color='0.3',lw=1));ax.add_patch(Polygon([[-.1,.995],[0,1.13],[.1,.995]],fill=False,closed=False,edgecolor='0.3',lw=1));ax.plot([-1.01,-1.08,-1.08,-1.01],[.15,.12,-.12,-.15],c='0.3');ax.plot([1.01,1.08,1.08,1.01],[.15,.12,-.12,-.15],c='0.3');sc=ax.scatter(xy[:,0],xy[:,1],c=F[ref],cmap='RdBu_r',norm=norm,s=220,edgecolor='0.3',lw=.6);ax.scatter(*xy[chs.index('C3')],s=340,facecolors='none',edgecolor='#111111',lw=1.2)
 for (x,y),ch in zip(xy,chs):ax.text(x,y,ch,ha='center',va='center',fontsize=7.5,color='black')
 ax.set(xlim=(-1.16,1.16),ylim=(-1.06,1.18),aspect='equal',title=lab);ax.axis('off')
fig.colorbar(sc,ax=axs,shrink=.68,label='Adjusted SMR–high-beta correlation');fig.savefig(M/'figure3.pdf');plt.close(fig)
print('Matched scalp support:',pp, '\n',F)
