"""Rebuild typeset results and the paired plot from metrics.csv."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

names = {
 'majority':'Majority', 'word':'Word SVM', 'word_aug':'Word SVM + aug.',
 'char':'Character SVM', 'char_aug':'Character SVM + aug.',
 'both':'Word + character', 'both_aug':'Word + character + aug.',
 'repair':'Repaired sparse', 'distil':'DistilBERT', 'mini':'MiniLM',
 'mini_fixed':'Repaired MiniLM', 'raw_mix':'Fusion without repair', 'fusion':'Repaired fusion'}
pal={'word':'#A94A35','char':'#A97409','both_aug':'#3D6DA7',
     'repair':'#037A6C','mini':'#7954A0','fusion':'#092A40'}
with open('results/metrics.csv') as f:
    data={(r['model'],r['case']):(100*float(r['accuracy']),100*float(r['macro_f1']))
          for r in csv.DictReader(f)}

rows=[]
for m,label in names.items():
    if (m,'clean') not in data:
        continue
    acc,f1=data[m,'clean']
    one=data[m,'one'][0]
    noisy,mf=data[m,'two_mean']
    if m in ('repair','mini','raw_mix'):
        rows.append(r'\midrule')
    v=[label,*[f'{x:.2f}' for x in (acc,f1,one,noisy,mf,acc-noisy)]]
    if m=='fusion':
        v=[r'\textbf{'+x+'}' for x in v]
    rows.append(' & '.join(v)+r' \\')
Path('report/rows.tex').write_text('\n'.join(rows)+'\n')
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(7.1,2.85))
fig.subplots_adjust(left=.085,right=.755,bottom=.15,top=.89)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=6,colors='#405465')
ax.set_axisbelow(True)
ax.grid(axis='y',color='#dfe6ea',linewidth=.75)
ax.set_xticks([0,1,2],['Original','One edit','Two edits'])
ax.set_yticks([70,75,80,85,90,95])
ax.set_ylim(68.8,96)
ax.set_xlim(-.08,2.06)
ax.text(0,1.04,'Accuracy (%)',transform=ax.transAxes,color='#405465')
lines=[]
for m,color in pal.items():
    if (m,'clean') not in data:
        continue
    series=[data[m,c][0] for c in ('clean','one','two_mean')]
    ax.plot([0,1,2],series,marker='o',ms=4.5,lw=2 if m in ['repair','fusion'] else 1.5,color=color)
    lines.append((series[-1],m,color))
base=68
for value,m,color in sorted(lines):
    h=max(base,value)
    label={'word':'Words','char':'Characters','both_aug':'Joint + aug.','repair':'Repair','fusion':'Fusion'}.get(m,names[m])
    ax.annotate(f'{label}  {value:.1f}',(2,value),xytext=(2.12,h),
                va='center',color=color,fontsize=9,
                arrowprops=dict(arrowstyle='-',lw=.65,color=color,shrinkB=4,shrinkA=1))
    base=h+2.35
for ext in ('pdf','png'):
    fig.savefig('report/accuracy.'+ext,dpi=180,bbox_inches='tight',pad_inches=.05)

