"""Export the independently verified correction results; no models or new scores."""
import hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_RESULT_v01.json'
AUDIT=ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_INDEPENDENT_AUDIT_v01.json'
OUT=ROOT/'evidence/figures/SPILLOVER_CORRECTION_COMBINED_v01'
result=json.loads(SOURCE.read_text());audit=json.loads(AUDIT.read_text())
assert audit['status'].startswith('passed') and result['development_gate_passed'] is False
assert all(not OUT.with_suffix(ext).exists() for ext in ('.png','.pdf','.svg'))
OUT.parent.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(2,2,figsize=(11.8,8.0),layout='constrained')
before='#7c8896';after='#147d92';failure='#b74f38'
def bars(ax,labels,pre,corrected):
    x=np.arange(len(labels))
    for dx,y,label,color in [(-.18,pre,'Pre-only',before),(.18,corrected,'Local-00',after)]:
        bs=ax.bar(x+dx,y,width=.34,color=color,label=label)
        ax.bar_label(bs,labels=[f'{v:.4f}' for v in y],padding=3,fontsize=8)
    ax.set_xticks(x,labels);ax.set_ylim(0,max(pre+corrected)*1.35);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
ax=axs[0,0];g=[result['grid'][str(i)]['scaled_mae']['all'] for i in (0,1)]
bars(ax,['G = 0','G = 0.95'],[x['pre_only_rmse'] for x in g],[x['local00_rmse'] for x in g])
ax.set_title('A  Overall audit bias decreases',loc='left',fontweight='bold');ax.set_ylabel('Bias RMSE relative to C (scaled MAE)');ax.legend(frameon=False,fontsize=9)
ax=axs[0,1];worlds=sorted([w for w in result['worlds'] if w['group_level']==1],key=lambda w:w['base_world']);s=[w['scores']['scaled_mae']['all'] for w in worlds]
bars(ax,['Base '+str(i) for i in range(1,5)],[abs(x['pre_only_bias']) for x in s],[abs(x['local00_bias']) for x in s])
ax.set_title('B  All four high-G bases improve',loc='left',fontweight='bold');ax.set_ylabel('Absolute audit bias (scaled MAE)')
ax=axs[1,0];f=result['grid']['0']['scaled_mae']['weekly']
bars(ax,['Weekly family, G = 0'],[f['pre_only_rmse']],[f['local00_rmse']])
ax.text(.02,.96,'RMSE increases 44.6%\nFamily guard fails',transform=ax.transAxes,va='top',color=failure,fontsize=10)
ax.set_title('C  A family-level reversal remains',loc='left',fontweight='bold');ax.set_ylabel('Audit bias RMSE (scaled MAE)')
ax=axs[1,1];scopes=['all','ar1','weekly','level_shift','variance_shift'];x=np.arange(len(scopes))
for dx,key,label,color in [(-.18,'0','G = 0',before),(.18,'1','G = 0.95',after)]:
    y=[result['pooled_same_state_mapping'][key]['scaled_mae'][f]['pre'] for f in scopes]
    ax.bar(x+dx,y,width=.34,color=color,label=label)
ax.axhline(.005,color=failure,ls='--',lw=1.4,label='Frozen threshold 0.005')
ax.set_xticks(x,['Overall','AR(1)','Weekly','Level\nshift','Variance\nshift']);ax.set_ylabel('Same-local-state loss difference RMS');ax.set_ylim(0,.026)
ax.legend(frameon=False,fontsize=8,loc='upper left');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
ax.set_title('D  Local-state mapping guard fails',loc='left',fontweight='bold')
fig.suptitle('Correction mechanism: substantial average improvement; full development gate fails',fontsize=13,fontweight='bold')
fig.supxlabel('Four independent base worlds. G, families, units and policies are dependent within a base; no confidence intervals or significance claim.',fontsize=9)
for ext in ('.png','.pdf','.svg'):fig.savefig(OUT.with_suffix(ext),dpi=200 if ext=='.png' else None)
plt.close(fig)
receipt=dict(status='exported_verified_results',source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),audit_sha256=hashlib.sha256(AUDIT.read_bytes()).hexdigest(),files={str(OUT.with_suffix(ext).relative_to(ROOT)):hashlib.sha256(OUT.with_suffix(ext).read_bytes()).hexdigest() for ext in ('.png','.pdf','.svg')},new_model_execution=False)
with (ROOT/'evidence/SPILLOVER_CORRECTION_COMBINED_FIGURE_v01.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
print(json.dumps(dict(status=receipt['status'],files=list(receipt['files']))))
