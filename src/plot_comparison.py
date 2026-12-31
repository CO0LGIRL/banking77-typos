"""Plot original and corrupted accuracy with explicit matched controls."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('results/v2/scores.csv') as f:
    data={r['model']:r for r in csv.DictReader(f)}
fig,ax=plt.subplots(figsize=(7.1,1.96))
ax.set(xlim=(0,100),ylim=(-.5,3.8))
ax.axis('off')
navy='#163349'
teal='#007766'
rust='#AE482F'
plt.rcParams['pdf.fonttype']=42
ax.text(20,3.45,'Original',color=navy,weight='bold',size=10)
ax.text(54,3.45,'Two edits',color=navy,weight='bold',size=10)
for x,t,color in [(20,'Raw',navy),(30,'Repaired',teal),(48,'Raw',rust),(87,'Repaired',teal)]:
    ax.text(x,2.95,t,color=color,weight='bold',size=9)
for i,(k,name) in enumerate([('ensemble','Ensemble'),('space','SPACE-3'),('hybrid','Hybrid')]):
    y=2.2-i*.95
    row=data[k]
    ax.axhline(y+.49,color='#d1dce4',lw=.8)
    ax.text(0,y,name,color=navy,va='center',weight='bold' if i==2 else 'normal')
    for x,c,col in [(20,'clean',navy),(30,'original_fixed',teal)]:
        ax.text(x,y,f"{100*float(row[c]):.2f}",color=col,va='center',size=10)
    a=100*float(data[k+'_raw']['mean_two'])
    b=100*float(row['mean_two'])
    u,v=[58+1.25*(q-76) for q in (a,b)]
    ax.plot([u,v],[y,y],color='#a1b5c5',lw=2,zorder=1)
    ax.scatter([u,v],[y,y],s=28,c=[rust,teal],zorder=2)
    ax.text(48,y,f'{a:.2f}',color=rust,va='center')
    ax.text(87,y,f'{b:.2f}',color=teal,va='center',weight='bold')
for ext in ('pdf','png'):
    fig.savefig('report/comparison.'+ext,dpi=190,bbox_inches='tight',pad_inches=.05)

