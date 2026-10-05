#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/TS_BPP/implementation/tests:/home/guanchenhao/BPP
export MPLCONFIGDIR=/data/guanchenhao/ts_bpp/audit/directed_effect_correspondence_20261002_v1/plot_cache
/data/guanchenhao/envs/bpp-cu128/bin/python -B - <<'PYREMOTE'
from dataclasses import replace
from pathlib import Path
import hashlib, inspect, json
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from test_structured_supervision import diagnostics, sidecar, mapped
from tsbpp.structured_supervision import monotonic_window_match, map_supervision
out=Path('/data/guanchenhao/ts_bpp/audit/directed_effect_correspondence_20261002_v1')
diag=diagnostics()
diag.update(boundary_times=torch.tensor([0.,5.,8.,12.]), action_times=torch.tensor([0.,5.,8.,12.]), boundary_logits=torch.zeros(4))
source=replace(sidecar(),prompt_state_windows=torch.tensor([[4.9,5.1],[12.,12.]]), state_confidence=torch.ones(2),locator_targets=torch.tensor([[1.,0.],[0.,1.]]), prompt_transition_windows=torch.tensor([[4.,10.]]), transition_confidence=torch.ones(1), transition_state_pairs=torch.tensor([[0,1]]),effect_targets=torch.ones(2,1),effect_weights=torch.ones(2,1))
intervals=torch.tensor([[0.,5.],[5.,8.],[8.,12.]])
old=monotonic_window_match(intervals,source.prompt_transition_windows,torch.ones(3,dtype=torch.bool),torch.ones(1,dtype=torch.bool))
new=mapped(diag,source)
assert old.predicted_to_reference.tolist()==[-1,0,-1] and not new.effect_weights.any()
positive=dict(diag)
positive.update(boundary_times=torch.tensor([0.,5.,12.]),state_valid=torch.ones(1,3,dtype=torch.bool),transition_valid=torch.ones(1,2,dtype=torch.bool))
accepted=mapped(positive,source)
assert accepted.effect_weights[0].tolist()==[0.,.625]
raw_iou=[]
for a,b in intervals.tolist():
    raw_iou.append(max(0.,min(b,10.)-max(a,4.))/(max(b,10.)-min(a,4.)))
fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
axes[0].bar(['0 to 5','5 to 8','8 to 12'],raw_iou,color=['#829ab1','#e58e26','#829ab1'])
axes[0].set_title('Time-only correspondence')
axes[0].set_ylabel('Temporal overlap (IoU)')
axes[0].set_ylim(0,1)
axes[1].bar(['0 to 5','5 to 8','8 to 12'],new.effect_weights[0].tolist(),color='#486581')
axes[1].set_title('Directed-condition gate')
axes[1].set_ylabel('Mapped effect supervision weight')
axes[1].set_ylim(0,1)
axes[1].text(.5,.6,'All unknown: no adjacent pair connects\nboth annotated conditions',ha='center',transform=axes[1].transAxes)
axes[2].bar(['0 to 5','5 to 12'],accepted.effect_weights[0].tolist(),color=['#829ab1','#2a9d8f'])
axes[2].set_title('Matching endpoints: positive control')
axes[2].set_ylabel('Mapped effect supervision weight')
axes[2].set_ylim(0,1)
for ax in axes:
    ax.set_xlabel('Prediction-owned prompt interval (seconds)')
    ax.grid(axis='y',alpha=.2)
fig.suptitle('Constructed label-mapping checks; not learned accuracy or LIBERO success',fontsize=13)
fig.savefig(out/'directed_condition_mapping.png',dpi=160)
plt.close(fig)
path=Path(inspect.getsourcefile(map_supervision))
fixture_path=Path(inspect.getsourcefile(diagnostics))
script_path=out/'visualize_mapping.sh'
report=dict(scope='Synthetic condition-window fixtures; no neural forward, physical data, inference or task success',source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),reference_transition=[4,10],reference_condition_windows=source.prompt_state_windows.tolist(),old_time_only_pairs=old.diagnostics['matched_pairs'],old_iou=raw_iou,new_weights=new.effect_weights.tolist(),positive_control_weights=accepted.effect_weights.tolist(),forward_segmentation_changed=False,plot_sha256=hashlib.sha256((out/'directed_condition_mapping.png').read_bytes()).hexdigest())
report.update(fixture_source=str(fixture_path),fixture_source_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),script_source=str(script_path),script_source_sha256=hashlib.sha256(script_path.read_bytes()).hexdigest())
(out/'mapping_visualization.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
PYREMOTE
