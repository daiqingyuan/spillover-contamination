"""Standalone scientific diagnostic figure from independently checked saved data."""
from pathlib import Path
import csv,hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1];E=ROOT/'evidence';OUT=E/'figures/CORRECTION_FAILURE_DIAGNOSTIC_v01'
load=lambda p:json.loads((E/p).read_text())
mapping=load('CORRECTION_MAPPING_DIAGNOSTIC_v01.json');family=load('CORRECTION_FAMILY_DIAGNOSTIC_v01.json')
assert load('CORRECTION_DIAGNOSTIC_NUMERIC_VERIFICATION_v01.json')['status'].startswith('passed')
assert all(not OUT.with_suffix(ext).exists() for ext in ('.png','.pdf','.svg'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(2,2,figsize=(11.5,7.6),layout='constrained');blue='#147d92';grey='#7c8896';red='#b74f38'
ax=axs[0,0];xx=np.arange(3);counts=[32,24,16]
bs=ax.bar(xx,counts,color=[grey,blue,red],width=.6);ax.bar_label(bs,padding=3)
ax.set_xticks(xx,['Z / complement','P panels','B / complement']);ax.set_ylim(0,40);ax.set_ylabel('Pairs with canonical exposure')
ax.text(.02,.97,'All policies expose 32 units',transform=ax.transAxes,va='top');ax.set_title('A  Fixed unit count changes pair coverage',loc='left',fontweight='bold')
ax=axs[0,1];states=['00','01','10','11'];x=np.arange(4)
for dx,g,col,label in [(-.18,0,grey,'G = 0'),(.18,1,blue,'G = 0.95')]:
    rows=mapping['pooled_pre_scaled_all_states'];v=[next(r['rms'] for r in rows if r['G']==g and r['state']==s) for s in states]
    ax.bar(x+dx,v,width=.34,color=col,label=label)
ax.axhline(.005,color=red,ls='--',lw=1);ax.set_xticks(x,states);ax.set_ylim(0,.024);ax.legend(frameon=False,fontsize=9)
ax.set_ylabel('Same-state pre loss difference RMS');ax.set_title('B  High-G energy concentrates in 00 / 11',loc='left',fontweight='bold')
ax=axs[1,0];f=family['focus']['world_03/weekly']['mae']['means'];values=[f['pre_bias'],f['local_bias']]
bs=ax.bar([0,1],values,color=[grey,blue],width=.5);ax.bar_label(bs,labels=[f'{v:+.5f}' for v in values],padding=3)
ax.axhline(0,color='#333333',lw=.8);ax.set_xticks([0,1],['C minus V','C minus M00']);ax.set_ylim(-.004,.014)
ax.text(.02,.97,'M00 MAE 1.56813 < C MAE 1.57811',transform=ax.transAxes,va='top',fontsize=9)
ax.set_ylabel('Reference bias, raw MAE');ax.set_title('C  Weekly base02: reference shifts past C',loc='left',fontweight='bold')
ax=axs[1,1]
with (E/'CORRECTION_FAMILY_UNITS_v01.csv').open() as stream:
    rows=[r for r in csv.DictReader(stream) if r['world_key']=='world_03' and r['period']=='pre' and r['family']=='weekly' and r['metric']=='scaled_mae']
rows.sort(key=lambda r:int(r['unit']));values=[float(r['local_bias'])/16 for r in rows];units=[r['unit'] for r in rows]
ax.bar(np.arange(16),values,color=[blue if v>=0 else red for v in values]);ax.axhline(0,color='#333333',lw=.8)
ax.set_xticks(np.arange(16),units,fontsize=8);ax.set_xlabel('Unit ID (all 16 weekly units retained)');ax.set_ylabel('Contribution to mean scaled bias')
ax.set_title('D  Concentrated influence, multiple contributors',loc='left',fontweight='bold')
for ax in axs.flat:ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Failure localization: composition changes and reference drift',fontweight='bold',fontsize=14)
fig.supxlabel('Post-hoc saved-prediction diagnostics. No retraining, no repaired score, and no identification of a unique training mechanism.',fontsize=9)
for ext in ('.png','.pdf','.svg'):fig.savefig(OUT.with_suffix(ext),dpi=200 if ext=='.png' else None)
plt.close(fig)
receipt=dict(status='exported_verified_failure_diagnostics',new_model_execution=False,files={str(OUT.with_suffix(ext).relative_to(ROOT)):hashlib.sha256(OUT.with_suffix(ext).read_bytes()).hexdigest() for ext in ('.png','.pdf','.svg')})
with (E/'CORRECTION_DIAGNOSTIC_FIGURE_v01.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
print(receipt['status'])
