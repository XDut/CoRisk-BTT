"""Retrospective CBC-only evaluation of the binary risk-control component.
No iron labels: this script never evaluates joint-state CoRisk-BTT on clinical records.
Usage: python clinical.py --csv 'HPLC data_4129.csv' --out results/clinical
"""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import beta
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
import xgboost
from core import rank_threshold
F=['RBC','HB','MCV','MCH','MCHC','RDWcv']
BTT='Beta Thalassaemia carrier'
NEG=['Normal','HbE carrier','HbS carrier','HbD carrier']
ALPHA=.05; DELTA=.05
SEEDS=[2026,2027,2028,2029,2030]

def cp(k,n):
    if not n: return (np.nan,np.nan)
    return (float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.)

def models(seed):
    return [('Logistic',make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),
            ('RF',RandomForestClassifier(n_estimators=120,min_samples_leaf=8,n_jobs=2,random_state=seed)),
            ('SVM',make_pipeline(StandardScaler(),SVC(C=2))),
            ('XGB',XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.08,subsample=.9,colsample_bytree=.9,n_jobs=2,random_state=seed,verbosity=0))]

def summarize(y,s,t,diagnosis,sex,mcv):
    p=s>=t; b=y==1; n=~b; tp=int(p[b].sum()); tn=int((~p[n]).sum()); ref=int(p.sum());
    d=dict(n=len(y),n_btt=int(b.sum()),tp=tp,fn=int(b.sum())-tp,tn=tn,fp=int(n.sum())-tn,
           sensitivity=tp/b.sum(),specificity=tn/n.sum(),referral=ref/len(y),ppv=tp/ref if ref else np.nan,
           npv=tn/(len(y)-ref) if ref<len(y) else np.nan,auc=roc_auc_score(y,s),ap=average_precision_score(y,s))
    for name,k,m in [('sens',tp,int(b.sum())),('spec',tn,int(n.sum())),('ref',ref,len(y))]: d[name+'_lo'],d[name+'_hi']=cp(k,m)
    for label,mask in [('female_btt',b&(sex=='Female')),('male_btt',b&(sex=='Male')),('mcv80_btt',b&(mcv>=80)),('mcvlt80_btt',b&(mcv<80)),('hbe_negative',diagnosis=='HbE carrier'),('normal_negative',diagnosis=='Normal')]:
        d[label+'_n']=int(mask.sum()); d[label+'_ref']=int(p[mask].sum())
    return d

def run(df,scenario,seed):
    x=df[F].to_numpy(float); y=(df.Diagnosis==BTT).to_numpy(int); diagnosis=df.Diagnosis.to_numpy(); sex=df.Gender.to_numpy()
    group=pd.util.hash_pandas_object(df[F],index=False).to_numpy()
    strata=np.where(diagnosis==BTT,'BTT',np.where(diagnosis=='Normal','Normal','other_carrier'))
    folds=list(StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=seed).split(x,strata,group))
    tr=np.concatenate([folds[i][1] for i in range(5)]); ca=np.concatenate([folds[i][1] for i in range(5,8)]); te=np.concatenate([folds[i][1] for i in range(8,10)])
    assert not (set(group[tr])&set(group[ca]) or set(group[tr])&set(group[te]) or set(group[ca])&set(group[te]))
    assert len(set(np.concatenate([tr,ca,te])))==len(df)
    out=[]; splits=dict(scenario=scenario,seed=seed)
    for name,ix in [('train',tr),('cal',ca),('test',te)]:
        splits.update({name+'_n':len(ix),name+'_btt':int(y[ix].sum()),name+'_mcv80_btt':int(((y[ix]==1)&(x[ix,2]>=80)).sum())})
    def evaluate(name,s,t,k=0):
        out.append(dict(scenario=scenario,seed=seed,method=name,threshold=t,rank=k,**summarize(y[te],s[te],t,diagnosis[te],sex[te],x[te,2])))
    def add(name,s,t):
        evaluate(name+' default',s,t)
        t,k=rank_threshold(s[ca][y[ca]==1],ALPHA,DELTA); evaluate(name+' NP',s,t,k)
    add('Mentzer',-x[:,2]/x[:,0],-13.)
    for name,model in models(seed):
        model.fit(x[tr],y[tr]); s=model.decision_function(x) if name=='SVM' else model.predict_proba(x)[:,1]; add(name,s,0. if name=='SVM' else .5)
        if name=='XGB':
            sc=np.sort(s[ca][y[ca]==1]); k=int(np.floor((len(sc)+1)*ALPHA)); evaluate('XGB split conformal',s,sc[k-1] if k else -np.inf,k)
            ts=[]; ranks=[]
            for mask in [x[:,2]<80,x[:,2]>=80]:
                t,k=rank_threshold(s[ca][(y[ca]==1)&mask[ca]],ALPHA,DELTA/2); ts.append(t); ranks.append(k)
            evaluate('XGB MCV-subgroup NP',s,min(ts),min(ranks))
    return out,splits

def main():
    a=argparse.ArgumentParser(); a.add_argument('--csv',required=True); a.add_argument('--out',default='results/clinical'); args=a.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(args.csv); raw['Diagnosis']=raw.Diagnosis.str.strip(); assert raw[F].notna().all().all() and np.isfinite(raw[F].to_numpy()).all() and (raw[F]>0).all().all()
    base=raw[raw.Diagnosis.isin([BTT]+NEG)].copy(); flagged=(base.MCV<35)|(base.HB>25)|(base.MCHC>45)|(base.MCH>50)
    meta=dict(raw_n=len(raw),raw_labels={str(k):int(v) for k,v in raw.Diagnosis.value_counts().items()},primary_n=len(base),primary_btt=int((base.Diagnosis==BTT).sum()),excluded_other_labels=len(raw)-len(base),flagged_n=int(flagged.sum()),flagged_btt=int((flagged&(base.Diagnosis==BTT)).sum()),duplicates_cbc=int(base.duplicated(F).sum()),duplicates_cbc_label=int(base.duplicated(F+['Diagnosis']).sum()),sha256=hashlib.sha256(Path(args.csv).read_bytes()).hexdigest(),features=F,alpha=ALPHA,delta=DELTA,seeds=SEEDS,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__)
    rows=[]; split=[]
    for scenario,data,seeds in [('primary',base,SEEDS),('quality_sensitivity',base[~flagged],SEEDS[:1])]:
        for seed in seeds:
            m,s=run(data,scenario,seed); rows+=m; split.append(s); print(scenario,seed,s,flush=True)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); pd.DataFrame(split).to_csv(out/'splits.csv',index=False)
    pd.DataFrame(rows).query("scenario=='primary'").groupby('method')[['sensitivity','specificity','referral','auc','ap']].agg(['mean','std','min','max']).to_csv(out/'summary.csv')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print('Done',flush=True)
if __name__=='__main__': main()
