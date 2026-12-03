"""Synthetic CBC benchmark. Not for clinical use."""
import argparse, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binom
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
import xgboost
from core import rank_threshold, score, choose_weight
F=['Hb','RBC','MCV','MCH','MCHC','RDW']; W=(0,.25,.5,1,2,3,4,6,8)
COUNTS={'train':[3000,1800,900,500],'pilot':[2000,1200,600,400],'cal':[2000,1200,600,400],'test':[10000,6000,3000,2000]}
def generate(rng, counts, scenario='signal', shift=False):
    means=np.array([[4.75,89,33.5,13.1],[4.15,72,31.,16.5],[5.5,66,32.5,14.],[4.65,63,30.3,17.5]])
    if scenario=='overlap': means[3]=[4.25,71,31,16.6]
    sd=np.array([.55,8,1.7,1.8]); corr=np.array([[1,-.25,.05,-.10],[-.25,1,.25,-.25],[.05,.25,1,-.10],[-.10,-.25,-.10,1]])
    cov=sd[:,None]*corr*sd[None,:]; xs=[]; ys=[]
    for g,n in enumerate(counts):
        r,m,c,d=rng.multivariate_normal(means[g],cov,n).T
        if shift and g==3: r-=.65; m+=5; d-=.5
        r=np.clip(r,2,8); m=np.clip(m,40,115); c=np.clip(c,25,38); d=np.clip(d,10,27)
        mch=m*c/100; hb=r*mch/10
        xs.append(np.c_[hb,r,m,mch,c,d]); ys.append(np.full(n,g))
    x=np.concatenate(xs); y=np.concatenate(ys); i=rng.permutation(len(y)); return x[i],y[i]
def xgb(seed): return XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.08,subsample=.9,colsample_bytree=.9,n_jobs=2,random_state=seed,verbosity=0)
def threshold(s,y): return min(rank_threshold(s[y==g],a,.025)[0] for g,a in [(2,.05),(3,.02)])
def conf(s,a):
    k=int(np.floor((len(s)+1)*a)); return np.sort(s)[k-1] if k>0 else -np.inf
def ltt(s,y,grid):
    return max((t for t in grid if all(binom.cdf(np.sum(s[y==g]<t),np.sum(y==g),a)<=.05/(2*len(grid)) for g,a in [(2,.05),(3,.02)])),default=-np.inf)
def evaluate(name,s,y,t,scenario,seed,test,w):
    d=s>=t; b=y>=2
    return dict(scenario=scenario,seed=seed,test=test,method=name,threshold=t,weight=w,fnr=np.mean(~d[b]),fnr0=np.mean(~d[y==2]),fnr1=np.mean(~d[y==3]),referral=np.mean(d),specificity=np.mean(~d[~b]),auc=roc_auc_score(b,s),ap=average_precision_score(b,s),miss0=int(np.sum(~d[y==2])),miss1=int(np.sum(~d[y==3])),n0=int(np.sum(y==2)),n1=int(np.sum(y==3)))
def run_split(data,scenario,seed,extras=None):
    tr,pi,ca,te=[data[k] for k in ('train','pilot','cal','test')]; xt,yt=tr; yp=pi[1]; yc=ca[1]; out=[]
    tests={'iid':te,**(extras or {})}; Xs={k:v[0] for k,v in tests.items()}; Xs.update(pilot=pi[0],cal=ca[0]); methods=[]
    def add(n,s,t,w=None): methods.append((n,s,t,w))
    def fit(model,y,sw=None):
        if sw is None: model.fit(xt,y)
        else: model.fit(xt,y,sample_weight=sw)
        return {k:model.predict_proba(x) for k,x in Xs.items()}
    men={k:-x[:,2]/x[:,1] for k,x in Xs.items()}; add('Mentzer <=13',men,-13); add('Mentzer risk',men,threshold(men['cal'],yc))
    for name,model in [('Logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=500))),('RF',RandomForestClassifier(n_estimators=80,min_samples_leaf=8,n_jobs=2,random_state=seed)),('SVM',make_pipeline(StandardScaler(),SVC(C=2,probability=True,random_state=seed))),('Binary XGB',xgb(seed))]:
        p=fit(model,yt>=2); ss={k:v[:,1] for k,v in p.items()}; add(name+' default',ss,.5); add(name+' risk',ss,threshold(ss['cal'],yc))
    pb=fit(xgb(seed),yt>=2); qi=fit(xgb(seed),yt%2==1)
    joint={k:np.c_[(1-pb[k][:,1])*(1-qi[k][:,1]),(1-pb[k][:,1])*qi[k][:,1],pb[k][:,1]*(1-qi[k][:,1]),pb[k][:,1]*qi[k][:,1]] for k in Xs}
    w=choose_weight(joint['pilot'],yp,W); js={k:score(v,w) for k,v in joint.items()}; add('Independent rescue risk',js,threshold(js['cal'],yc),w)
    cost=fit(xgb(seed),yt>=2,np.where(yt==3,4.,1.)); cs={k:v[:,1] for k,v in cost.items()}; add('Cost-sensitive risk',cs,threshold(cs['cal'],yc))
    p=fit(xgb(seed),yt); ss={k:score(v,0) for k,v in p.items()}
    add('Four-state default',ss,.5); add('Pooled NP',ss,rank_threshold(ss['cal'][yc>=2],.05,.05)[0]); add('Subgroup NP',ss,threshold(ss['cal'],yc))
    add('Pooled split conformal',ss,conf(ss['cal'][yc>=2],.05)); add('Mondrian split conformal',ss,min(conf(ss['cal'][yc==2],.05),conf(ss['cal'][yc==3],.02)))
    add('Learn-then-test grid',ss,ltt(ss['cal'],yc,np.unique(np.quantile(ss['pilot'],np.linspace(0,1,31)))))
    w=choose_weight(p['pilot'],yp,W); rs={k:score(v,w) for k,v in p.items()}; add('Rescue default',rs,.5,w); add('CoRisk-BTT',rs,threshold(rs['cal'],yc),w)
    for test,(x,y) in tests.items():
        for name,s,t,w in methods: out.append(evaluate(name,s[test],y,t,scenario,seed,test,w))
    return out
def mc():
    rng=np.random.default_rng(789); rows=[]
    for n0,n1 in [(72,183),(600,400),(50,100)]:
        r=5000; ranks=[]
        for n,a in [(n0,.05),(n1,.02)]: ranks.append(rank_threshold(np.arange(n),a,.025)[1])
        ts=[rng.beta(k,n+1-k,r) if k else np.full(r,-np.inf) for k,n in zip(ranks,[n0,n1])]; t=np.minimum(*ts)
        rows.append(dict(n0=n0,n1=n1,reps=r,violations=int(np.sum((t>.05)|(t>.02))),fallbacks=int(np.sum(~np.isfinite(t)))))
    return rows
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='results'); ap.add_argument('--csv'); args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); rows=[]
    if args.csv:
        df=pd.read_csv(args.csv); assert set(F+['btt','iron_deficiency','split'])<=set(df.columns); assert np.isfinite(df[F].to_numpy(float)).all(); assert df[['btt','iron_deficiency']].isin([0,1]).all().all(); assert set(df.split)==set(COUNTS); assert 'patient_id' not in df or df.patient_id.is_unique
        data={k:(d[F].to_numpy(float),2*d.btt.to_numpy(int)+d.iron_deficiency.to_numpy(int)) for k,d in df.groupby('split')}; assert all(set(y)=={0,1,2,3} for x,y in data.values()); rows=run_split(data,'provided',2026)
    else:
        for scenario in ('signal','overlap'):
            for seed in (2026,2027,2028):
                rng=np.random.default_rng(seed); data={k:generate(rng,c,scenario) for k,c in COUNTS.items()}; extras={'mixture':generate(rng,[10000,6000,1000,4000],scenario),'conditional_shift':generate(rng,COUNTS['test'],scenario,True)}; rows+=run_split(data,scenario,seed,extras); print(scenario,seed,flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False); df.groupby(['scenario','test','method'])[['fnr','fnr0','fnr1','referral','specificity','auc','ap']].agg(['mean','std']).to_csv(out/'summary.csv'); pd.DataFrame(mc()).to_csv(out/'coverage.csv',index=False)
    (out/'metadata.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,counts=COUNTS,weights=W),indent=2))
if __name__=='__main__': main()
