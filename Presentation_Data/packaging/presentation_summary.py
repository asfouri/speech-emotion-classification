from pathlib import Path
import shutil
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parents[1]
app=root/'Submission/Speech_Emotion_Classification'
talk=root/'Presentation_Data'
arc=talk/'archive'
res=arc/'results'
figs=talk/'figures'
def table(name):
    return pd.read_csv(res/name)
baseline=table('benchmark/ranked_setups.csv')
extra=table('temporal_smile/ranked_setups.csv')
gen=table('generalization/all_ranked.csv')
print('Benchmarks:',len(baseline),len(table('temporal_smile/screen_ranked.csv')),len(extra),len(gen))
r=table('ridge_320/predictions.csv')
s=table('final_566/predictions.csv')
assert r[['filename','emotion','actor']].equals(s[['filename','emotion','actor']])
paired=r[['filename','actor','emotion']].assign(ridge=r.predicted,svm=s.predicted,ridge_correct=r.correct,svm_correct=s.correct)
paired.to_csv(talk/'paired_predictions.csv',index=False)
actors=paired.groupby('actor').agg(recordings=('filename','size'),ridge_correct=('ridge_correct','sum'),svm_correct=('svm_correct','sum'))
actors['ridge_minus_svm']=actors.ridge_correct-actors.svm_correct
actors.to_csv(talk/'paired_actors.csv')
print(actors.ridge_minus_svm.apply(np.sign).value_counts())
labels=pd.read_csv(arc/'data/splits.csv')
counts=pd.crosstab(labels.emotion,labels.split)[['train','test']]
counts['total']=counts.sum(axis=1)
counts.to_csv(talk/'class_counts.csv')
print(counts)
rows=[]
def add(name,dim,row,train=np.nan,test=np.nan):
    rows.append(dict(setup=name,features=dim,cv_train_pct=train,cv_validation_pct=row.accuracy_pct,
        cv_balanced_pct=row.balanced_accuracy_pct,cv_macro_f1_pct=row.macro_f1_pct,heldout_accuracy_pct=test))
for name,source,setting in [('High-pass SVM','highpass','reference'),('High-pass + Wiener SVM','highpass_wiener','reference'),
                            ('Class-weighted high-pass SVM','highpass','balanced')]:
    row=baseline[(baseline.source==source)&(baseline.setup==setting)&(baseline.model=='SVC')].iloc[0]
    add(name,121,row,test=860/1552*100 if setting=='reference' and source=='highpass' else np.nan)
for name,parts,smile in [('Both acoustic branches',0,'none'),('Add three segments',3,'none'),('Add openSMILE',3,'both')]:
    row=extra[(extra.model=='SVC_242_weights_C2')&(extra.segments==parts)&(extra.smile==smile)].iloc[0]
    add(name,row.features,row,gen.loc[gen.setup=='all_rbf_C2_g1','train_pct'].iloc[0] if smile=='both' else np.nan,
        100*s.correct.mean() if smile=='both' else np.nan)
for key,name in [('pca220_rbf_C2_g1','PCA and SVM'),('all_ridge_a100','Ridge alpha 100'),
                 ('anova320_ridge_a100','ANOVA and Ridge alpha 100'),('anova320_ridge_a1000','ANOVA and Ridge alpha 1000')]:
    row=gen[gen.setup==key].iloc[0]
    rows.append(dict(setup=name,features=row.width,cv_train_pct=row.train_pct,cv_validation_pct=row.val_pct,
                     cv_balanced_pct=row.balanced_pct,cv_macro_f1_pct=row.macro_f1_pct,
                     heldout_accuracy_pct=100*r.correct.mean() if key=='anova320_ridge_a100' else np.nan))
summary=pd.DataFrame(rows)
summary.to_csv(talk/'model_comparison.csv',index=False,float_format='%.5f')
print(summary.round(2).to_string(index=False))
ink='#142E45'
teal='#007568'
blue='#23649F'
rust='#AC4824'
muted='#466071'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'xtick.color':muted,'ytick.color':ink,'font.size':13})
def chart(title, note):
    fig,ax=plt.subplots(figsize=(12.8,7.2))
    fig.subplots_adjust(left=.285,right=.90,top=.745,bottom=.18)
    fig.text(.052,.875,title,fontsize=25,weight='bold')
    fig.text(.052,.804,note,fontsize=14,color=muted)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=10)
    ax.grid(axis='x',color='#DEEAEC',zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    return fig,ax
def save(fig,name,note):
    fig.text(.052,.055,note,fontsize=12,color=muted)
    fig.savefig(figs/name,dpi=150,facecolor='white')
    plt.close(fig)
fig,ax=chart('Which features improved recognition?', 'Mean validation accuracy across five speaker folds  /  5,889 development clips')
names=['High-pass SVM (121)','Both branches (242)','Add three segments (350)','Add openSMILE (566)','Selected Ridge (320)']
vals=summary.iloc[[0,3,4,5,8]].cv_validation_pct.to_numpy()
for i,(x,c) in enumerate(zip(vals,[blue,blue,blue,blue,teal])):
    ax.hlines(i,55,x,color=c,linewidth=3,alpha=.55)
    ax.scatter(x,i,color=c,s=175,zorder=4)
    ax.text(x+.17,i,f'{x:.2f}%',va='center',fontsize=15,weight='bold',color=c)
ax.set(yticks=range(5),yticklabels=names,xlim=(55,62.25),ylim=(4.4,-.4),xticks=range(55,63))
save(fig,'01_features.png','The middle three models use the same weighted SVM. Adding temporal features gained 2.58 percentage points.')
fig,ax=chart('Ridge narrowed the training–validation gap','Mean accuracy on matched folds  /  the same speakers stayed together throughout')
ax.set(yticks=[0,1,2],yticklabels=['RBF SVM (566)','Ridge (566)','ANOVA + Ridge (320)'],xlim=(53,99),ylim=(2.6,-.65))
for i,(_,row) in enumerate(summary.iloc[[5,7,8]].iterrows()):
    v,t=row.cv_validation_pct,row.cv_train_pct
    ax.hlines(i,v,t,color='#A8BFCA',linewidth=4)
    ax.scatter([v,t],[i,i],color=[teal,blue],s=190,zorder=4)
    ax.text(v-1,i,f'{v:.2f}%',va='center',ha='right',weight='bold',color=teal)
    ax.text(t+1,i,f'{t:.2f}%',va='center',weight='bold',color=blue)
    ax.text((t+v)/2,i-.21,f'{t-v:.2f} pp',ha='center',weight='bold',color=ink)
ax.scatter([],[],color=teal,label='Validation',s=90)
ax.scatter([],[],color=blue,label='Training',s=90)
ax.legend(frameon=False,loc='lower right')
save(fig,'02_generalization.png','Ridge with 320 features gave up 1.15 validation points relative to the SVM. Both Ridge models use alpha 100.')
fig,ax=chart('Anger had the highest recall','320-feature Ridge  /  share of each true emotion identified correctly on the 19 test actors')
cl=table('ridge_320/classification_report.csv').iloc[:6].sort_values('recall',ascending=False)
for i,(_,row) in enumerate(cl.iterrows()):
    value=100*row.recall
    ax.barh(i,value,height=.54,color=teal if i==0 else blue)
    ax.text(value+1.25,i,f'{value:.2f}%',va='center',weight='bold',fontsize=15)
ax.set(yticks=range(6),yticklabels=cl.emotion.str.capitalize(),xlim=(0,100),ylim=(5.5,-.5))
save(fig,'03_recall.png','The most frequent error was fear predicted as sadness, accounting for 49 of the 265 fear clips.')
shutil.copy2(res/'ridge_320/confusion_matrix.png',figs/'04_confusion.png')
shutil.copy2(res/'generalization/generalization.png',figs/'05_learning_curves.png')
for name in ('class_counts.csv','model_comparison.csv','paired_actors.csv'):
    shutil.copy2(talk/name,app/'results/comparison'/name)
for name in ('01_features.png','02_generalization.png'):
    shutil.copy2(figs/name,app/'results/comparison'/name)
from PIL import Image
preview=Image.new('RGB',(770,1299),'white')
for i,f in enumerate(sorted(figs.glob('*.png'))[:3]):
    preview.paste(Image.open(f).resize((770,433)),(0,433*i))
preview.save(root/'.validation/assignment_figures.png')
