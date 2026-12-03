"""Reproduce the three figures from the CoRisk-BTT manuscript's reported values.
Run with Python 3, NumPy and Matplotlib. No patient data are used.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import MultipleLocator

OUT = Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','DejaVu Sans'], 'font.size':9, 'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':8.5,'ytick.labelsize':9,'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'dejavusans','figure.facecolor':'white','axes.facecolor':'white','text.color':'#20272b','axes.labelcolor':'#20272b','axes.edgecolor':'#4d565c','xtick.color':'#20272b','ytick.color':'#20272b','axes.linewidth':0.65,'savefig.facecolor':'white','savefig.transparent':False})
INK='#28343c'; GRAY='#64727a'; TEAL='#176c70'; LIGHT='#edf5f4'; RULE='#bac5c8'; WARM='#f5f6f6'
mm=lambda x:x/25.4

def save(fig, name):
    for ext in ['pdf','eps','png']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=300 if ext=='png' else 600)
    plt.close(fig)

# Figure 1: design, not a clinical deployment diagram. Independent labeled cohorts
# are used in training/pilot/calibration; only CBC is supplied to the frozen rule.
f=plt.figure(figsize=(mm(160),mm(78)))
a=f.add_axes([0,0,1,1]); a.set_xlim(0,160); a.set_ylim(0,78); a.axis('off')
def txt(x,y,s,**kw): a.text(x,y,s,ha=kw.pop('ha','center'),va=kw.pop('va','center'),**kw)
def box(x,y,w,h,head,body,accent=False):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',facecolor=LIGHT if accent else 'white',edgecolor=TEAL if accent else GRAY,linewidth=0.9))
    txt(x+w/2,y+h-4.1,head,fontsize=9.3,fontweight='bold',color=TEAL if accent else INK)
    txt(x+w/2,y+(h-5)/2-1,body,fontsize=8.6,linespacing=1.22)
def arrow(x1,y1,x2,y2, dashed=False):
    a.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8.5,linewidth=0.9,color=GRAY,linestyle='--' if dashed else '-',shrinkA=0,shrinkB=0))
txt(3,74,'(a)  Model development and calibration',ha='left',fontweight='bold',fontsize=10)
txt(157,74,'Independent labeled cohorts',ha='right',fontsize=8.6,color=GRAY)
box(3,44,45,24,'1  Training','Six CBC indices + joint labels\nFit four-state classifier\nFreeze fitted model')
box(57,44,45,24,'2  Pilot selection','Independent pilot cohort\nCompare nine weights\nFreeze selected weight $w$',True)
box(111,44,46,24,'3  Final calibration','Independent calibration cohort\nCompute subgroup ranks\nSet $t^*=\\min(t_0,t_1)$',True)
arrow(48,56,57,56); arrow(102,56,111,56)
txt(80,40,'Carrier-only FNR target: 5%     |     Coexistence FNR target: 2%     |     $\\delta=0.05$',fontsize=8.6)
a.plot([3,157],[35,35],color=RULE,lw=.8)
txt(3,31,'(b)  Held-out testing and CBC-only inference',ha='left',fontweight='bold',fontsize=10)
box(3,5,30,20,'CBC input','Hb, RBC, MCV,\nMCH, MCHC, RDW')
box(40,5,33,20,'Frozen classifier','$\\hat p_0,\\hat p_1,\\hat p_2,\\hat p_3$\nFour-state outputs')
box(80,5,36,20,'Weighted score','$s_w=\\hat p_2+(1+w)\\hat p_3$\nFrozen $w$',True)
box(123,5,34,20,'Referral decision','$s_w\\geq t^*$: refer\nElse: lower priority',True)
for x1,x2 in [(33,40),(73,80),(116,123)]: arrow(x1,15,x2,15)
txt(80,1.8,'No observed iron deficiency label is required at inference.',fontsize=8.5,color=GRAY)
save(f,'Fig1')

# Figure 2: selected matched-risk comparators, exact Table main means and SD.
labels=['Subgroup NP','Cost-sensitive risk','Independent rescue risk','CoRisk-BTT']
mean=np.array([[1.01,.67,63.25],[1.53,.78,61.52],[2.00,.52,59.90],[2.16,.43,60.20]])
sd=np.array([[.55,.64,4.18],[1.27,.88,5.81],[.98,.19,3.13],[.80,.21,1.80]])
y=np.arange(4)[::-1]
f=plt.figure(figsize=(mm(160),mm(58)))
# Leave space for full method names. Different axes are explicitly labelled.
positions=[(.29,.21,.205,.65),(.54,.21,.205,.65),(.79,.21,.185,.65)]
for j,(pos,title,xlim,step,target) in enumerate(zip(positions,['(a)  Carrier-only FNR','(b)  Coexistence FNR','(c)  Referral rate'],[(0,6),(-.2,3),(0,80)],[2,1,20],[5,2,None])):
    ax=f.add_axes(pos)
    ax.axhspan(-.35,.35,facecolor=LIGHT,zorder=0)
    if target is not None: ax.axvline(target,color='#474747',lw=.8,ls='--',zorder=2)
    for i in range(4):
        col=TEAL if i==3 else GRAY
        ax.errorbar(mean[i,j],y[i],xerr=sd[i,j],fmt='D' if i==3 else 'o',ms=4.2,markerfacecolor=col if i==3 else 'white',markeredgecolor=col,markeredgewidth=.9,ecolor=col,elinewidth=.9,capsize=2.3,capthick=.9,zorder=3)
        # exact mean beside each marker, with text above the horizontal interval
        ax.annotate(f'{mean[i,j]:.2f}',(mean[i,j],y[i]),xytext=(0,6),textcoords='offset points',ha='center',va='bottom',fontsize=8.2,color=TEAL if i==3 else INK,fontweight='bold' if i==3 else 'normal')
    ax.set_xlim(*xlim); ax.set_ylim(-.5,3.65); ax.xaxis.set_major_locator(MultipleLocator(step)); ax.set_yticks(y)
    ax.set_yticklabels(labels if j==0 else ['']*4)
    if j==0:
        ax.get_yticklabels()[-1].set_fontweight('bold'); ax.get_yticklabels()[-1].set_color(TEAL)
    ax.tick_params(axis='y',length=0,pad=5); ax.tick_params(axis='x',length=3,pad=3)
    ax.set_axisbelow(True); ax.set_xlabel('Percent',labelpad=3); ax.set_title(title,loc='center',pad=5,fontsize=9,fontweight='bold')
    ax.spines[['top','right','left']].set_visible(False); ax.grid(axis='x',color='#e0e5e5',linewidth=.6,zorder=0)
save(f,'Fig2')

# Figure 3: exact reported primary held-out split values (no derived ROC curves).
metrics=['Sensitivity','Specificity','Referral rate']
series=[('XGBoost default',[57.52,99.11,3.36],'#ffffff','///','#64727a'),('XGBoost + NP',[98.23,70.00,32.97],TEAL,None,TEAL),('XGBoost + split conformal',[94.69,85.56,17.93],'#c8d0d2','..','#46535b')]
f=plt.figure(figsize=(mm(160),mm(66)))
ax=f.add_axes([.09,.16,.88,.68]); x=np.arange(3); w=.235
for i,(lab,vals,col,hatch,edge) in enumerate(series):
    b=ax.bar(x+(i-1)*w,vals,w*.88,label=lab,color=col,edgecolor=edge,linewidth=.85,hatch=hatch,zorder=3)
    for p,v in zip(b,vals): ax.text(p.get_x()+p.get_width()/2,v+1.7,f'{v:.2f}',ha='center',va='bottom',fontsize=8.6,fontweight='bold' if i==1 else 'normal',color=TEAL if i==1 else INK)
ax.set_xlim(-.54,2.54); ax.set_ylim(0,111); ax.set_xticks(x,metrics); ax.set_yticks(np.arange(0,101,20)); ax.set_ylabel('Percent'); ax.tick_params(axis='x',length=0,pad=5); ax.tick_params(axis='y',length=3,pad=3); ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',color='#dde4e4',lw=.6,zorder=0)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.03),ncol=3,frameon=False,fontsize=8.3,handlelength=1.5,columnspacing=1.2,handletextpad=.45,borderaxespad=0)
save(f,'Fig3')
