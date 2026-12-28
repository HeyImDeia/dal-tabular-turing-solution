"""G6 rows of a disjoint-worlds batch, corrected simulator: synthcity's TabDDPM (multinomial diffusion for columns with at most 10 levels, integer codes + quantile-to-normal for all other columns, exact duplicates dropped). The training length is set per table so that the share of fully saturated rows agrees with the real G6 rows.
A copy that collapsed to few distinct rows stays in with all its rows. Three models per world: default network with STEPS and 1.4*STEPS updates, larger network with BIG updates. usage: REPOFF=.. AUG=.. ddpmz2.py POOLSET rows_generated context_rows scored_rows seed tables"""
import sys,time,os
from scratch.donorlink.fastddpm2 import *
import scratch.donorlink.fastddpm2 as F2
from scratch.donorlink.ddpmz import hidden
STEPS=dict(T08=1500,T30=1000,T13=1300,T22=2200,T10=4500,T14=2300,T05=2800,T11=3000,T20=4500,T16=1700,T27=3000,T02=2500,T15=6000,T25=2800,T03=3500,T24=8000,T35=10000,T06=2500,T23=2500)
BIG=dict(T08=4500,T30=2200,T13=1800,T22=2500,T10=5000,T14=3500,T05=3000,T11=3500,T20=5000,T16=2200,T27=3200,T02=4500,T15=3000,T25=3500,T03=3500,T24=6000,T35=8000,T06=2500,T23=2500)
FAC=1.4,1.12
if int(os.environ.get('REPOFF','0'))>=932:
    # from batch z232 on (g6blow.py): real rows are saturated more often than the copies in these tables, and the longer training never fits -> fewer steps, second model with .85 instead of 1.4 times the steps
    STEPS.update(T22=1300,T35=3000,T11=2200,T05=2300,T13=1100,T08=1300,T14=2000,T25=3100);FAC=.85,1.
if __name__=='__main__':
    from scratch.donorlink.worlds import size,sample,allpos,ORDER
    OUT,N,NC,NP,seed,tabs=sys.argv[1],*(int(v) for v in sys.argv[2:6]),sys.argv[6];out=SIM/OUT/'g6';out.mkdir(parents=True,exist_ok=True);BD=np.load('scratch/g6_bounds.npz',allow_pickle=True)
    for n in (ORDER if tabs=='all' else tabs.split(',')):
        f=out/f'{n}.parquet';cl=out/f'{n}.claim2'
        if f.exists() or n not in STEPS and not os.environ.get('ALLT'):continue
        SA,SB=STEPS.get(n,2500),BIG.get(n,3500)  # tables without G6 rows in the test (only with ALLT=1): any length will do
        try:cl.open('x').close()
        except FileExistsError:continue
        t0=time.time();t=read_table(n);P=allpos(n);ref=t.x.iloc[P].reset_index(drop=True);num=list(t.num);cols=list(ref.columns);O=[];st=[]
        for i,(cfg,fs) in enumerate([(f'hc=10;hid=256;lay=3;lr=.002;steps={SA}',1.),(f'hc=10;hid=256;lay=3;lr=.002;steps={int(FAC[0]*SA)}',FAC[1]),(f'hc=10;hid=512;lay=4;lr=.001;steps={SB}',1.)]):
            m=size(n,fs);F2.IDX[:]=[np.searchsorted(P,sample(n,w//2,w%2,m,[seed,t.index,i,w])) for w in range(8)];F2.LIM.clear();x,h,_=run(t,ref,cfg,8,N,seed*10+i);x=x.reset_index(drop=True);k=x['__k'].to_numpy();x['__e']=x['__e'].astype(float)
            if num:
                V=x[num].to_numpy(float).copy();LM=F2.LIM[-8:]
                for w in range(8):q=np.flatnonzero(k==w);V[q]=hidden(V[q],n,LM[w][0][:len(num)],LM[w][1][:len(num)],BD)
                x[num]=V
            raw=(x['__e']>=.4).mean();x=x.drop_duplicates(cols+['__k']);x=x[x.groupby('__k').cumcount()<NC];c=x.groupby('__k').size();assert len(c)==8 and c.min()>=30,(n,cfg,c.tolist());st.append((round(raw,2),round((x['__e']>=.4).mean(),2),int(c.min())));k=x['__k'].to_numpy();x=x.drop(columns='__e');x['__r'],x['__c'],x['__p']=k//2,k%2,(x.groupby('__k').cumcount()<NP).astype(int).to_numpy();x['__k']=k+8*i;O.append(x)
        F2.IDX.clear();x=pd.concat(O,ignore_index=True)
        for c in t.cat:x[c]=x[c].astype(str)
        assert (x.groupby('__r')['__p'].sum()<=6*NP).all();x.to_parquet(f);print(OUT,n,'H',h,'rows',len(x),'saturated raw / without duplicates / smallest copy by setting',st,f'{time.time()-t0:.0f}s',flush=True)
