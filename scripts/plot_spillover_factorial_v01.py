"""Export the verified main-metric stress panel without touching model outputs."""
import csv
import hashlib
import json
from pathlib import Path
import platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'
FIG = EVIDENCE / 'figures/SPILLOVER_FACTORIAL_v01'
paths = [EVIDENCE / f'SPILLOVER_FACTORIAL_{name}_v01.csv' for name in ('GRID', 'WORLDS', 'ACTIVATION')]
tables = [list(csv.DictReader(p.open())) for p in paths]
grid, worlds, acts = [[r for r in rows if r['metric'] == 'scaled_mae'] for rows in tables]
audit = json.loads((EVIDENCE / 'SPILLOVER_FACTORIAL_INDEPENDENT_AUDIT_v01.json').read_text())
assert audit['status'] == 'passed_independent_complete_factorial_reconstruction'
assert all(not FIG.with_suffix(ext).exists() for ext in ('.png', '.pdf', '.svg'))
FIG.parent.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
    'axes.spines.right': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
fig, axs = plt.subplots(2, 2, figsize=(11.4, 8.2), layout='constrained')
comp, rand = '#147d92', '#b67536'
conditions = [('0', 'low'), ('0', 'high'), ('1', 'low'), ('1', 'high')]
labels = ['Low G\nLow T', 'Low G\nHigh T', 'High G\nLow T', 'High G\nHigh T']

ax = axs[0, 0]
activation = sorted((r for r in acts if r['group'] == 'overall'), key=lambda r: r['base_world'])
for j, (field, label, color) in enumerate([('A_G', 'Cross-group', comp), ('A_T', 'Cross-time', rand)]):
    values = np.array([float(r[field]) for r in activation])
    ax.scatter(j + np.linspace(-.11, .11, 8), values, s=35, color=color, zorder=3)
    ax.plot([j-.18, j+.18], [values.mean()]*2, color='#222222', lw=2.5)
    ax.text(j, values.max()+.002, f'mean {values.mean():.4f}\n8/8 positive', ha='center', fontsize=9)
ax.axhline(0, color='#555555', lw=.9)
ax.set_xticks([0, 1], ['Cross-group $A_G$', 'Cross-time $A_T$'])
ax.set_xlim(-.5, 1.5)
ax.set_ylim(-.002, .036)
ax.set_ylabel('Increase in RMS spillover effect')
ax.set_title('A  Both predeclared pressure checks pass', loc='left', fontweight='bold')
ax.grid(axis='y', alpha=.15)

ax = axs[0, 1]
overall = [next(r for r in grid if r['group'] == 'overall' and (r['G'], r['T']) == c) for c in conditions]
x = np.arange(4)
for dx, field, label, color in [(-.19, 'complement_rmse', 'Complement', comp), (.19, 'random_rmse', 'Random', rand)]:
    values = [float(r[field]) for r in overall]
    bars = ax.bar(x+dx, values, width=.36, color=color, label=label)
    ax.bar_label(bars, labels=[f'{v:.4f}' for v in values], fontsize=8, padding=3)
ax.set_xticks(x, labels)
ax.set_ylabel('Audit deviation RMSE; lower is better')
ax.set_ylim(0, .037)
ax.legend(frameon=False, loc='upper left', fontsize=9)
ax.set_title('B  Complete factorial grid', loc='left', fontweight='bold')
ax.grid(axis='y', alpha=.15)
ax.set_axisbelow(True)

ax = axs[1, 0]
hh = sorted((r for r in worlds if r['group'] == 'overall' and r['G'] == '1' and r['T'] == 'high'), key=lambda r: r['base_world'])
for j, r in enumerate(hh):
    c, q = abs(float(r['complement_audit_bias'])), abs(float(r['random_audit_bias']))
    ax.plot([j, j], [c, q], color='#b9b9b9', lw=1.4)
    ax.scatter(j-.045, c, s=38, color=comp, zorder=3)
    ax.scatter(j+.045, q, s=38, marker='s', color=rand, zorder=3)
ax.set_xticks(np.arange(8), [f'{i:02}' for i in range(1, 9)])
ax.set_xlabel('Independent base world')
ax.set_ylabel('Absolute audit deviation at high G, high T')
ax.set_ylim(0, .057)
ax.set_title('C  Main condition: 6/8 better; 04 and 05 worse', loc='left', fontweight='bold')
ax.grid(axis='y', alpha=.15)

ax = axs[1, 1]
families = ['ar1', 'weekly', 'level_shift', 'variance_shift']
changes = np.array([[-float(next(r for r in grid if r['group'] == f and (r['G'], r['T']) == c)['rmse_reduction_percent']) for c in conditions] for f in families])
limit = max(30., float(np.max(np.abs(changes))))
im = ax.imshow(changes, cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect='auto')
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{changes[i, j]:+.1f}%', ha='center', va='center', fontsize=9,
                color='white' if abs(changes[i, j]) > .62*limit else '#222222')
ax.set_xticks(np.arange(4), labels)
ax.set_yticks(np.arange(4), ['AR(1)', 'Weekly', 'Level shift', 'Variance shift'])
ax.set_title('D  Family RMSE change: negative favors complement', loc='left', fontweight='bold', fontsize=10)
fig.colorbar(im, ax=ax, shrink=.75, label='RMSE change (%)')
fig.suptitle('Spillover stress test | scaled MAE | 8 independent base worlds\nEach method uses its own finite policy reference; no confidence intervals or significance claims', fontsize=13)
for ext in ('.png', '.pdf', '.svg'):
    fig.savefig(FIG.with_suffix(ext), dpi=220, bbox_inches='tight')
plt.close(fig)
meta = {'matplotlib': matplotlib.__version__, 'numpy': np.__version__, 'python': platform.python_version(),
    'inference_environment_modified': False, 'metric': 'scaled_mae', 'independent_base_worlds': 8,
    'inputs': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'outputs': {str(FIG.with_suffix(ext).relative_to(ROOT)): hashlib.sha256(FIG.with_suffix(ext).read_bytes()).hexdigest() for ext in ('.png', '.pdf', '.svg')}}
with (EVIDENCE / 'SPILLOVER_FACTORIAL_FIGURE_v01.json').open('x') as f:
    json.dump(meta, f, indent=2)
    f.write('\n')
print(json.dumps(meta))
