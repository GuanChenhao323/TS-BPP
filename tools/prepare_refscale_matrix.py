#!/usr/bin/env python3
"""Prepare explicit A/B/C/D model recipes, without training or changing old runs.

The generated recipes are for run_refscale_zero_update.py / bounded approved
matrix training only. They are NOT new formal resolved configs and contain no
forged executed-package receipt. Full training must use the v2 formal preparer.
"""
import argparse,hashlib,json
from pathlib import Path
from omegaconf import OmegaConf
from tsbpp.refscale_protocol import ARMS,CONTRACT_ID,model_for_arm


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resolved-config',type=Path,required=True)
    p.add_argument('--config-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();raw=a.resolved_config.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=a.config_sha256:raise ValueError('Config hash mismatch')
    if a.output.exists():raise ValueError('Refuse to overwrite diagnostic matrix')
    cfg=OmegaConf.load(a.resolved_config)
    base=OmegaConf.to_container(cfg.model,resolve=True)
    models={arm:model_for_arm(base,arm) for arm in ARMS}
    a.output.mkdir(parents=True)
    receipts={}
    for arm,model in models.items():
        path=a.output/f'{arm}_model.json'
        path.write_text(json.dumps(model,indent=2)+'\n')
        receipts[arm]=dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           reference=ARMS[arm][0],normalization=ARMS[arm][1])
    report=dict(contract_id=CONTRACT_ID,status='recipes_only_no_model_or_optimizer_run',
        source_config=str(a.resolved_config.resolve()),source_config_sha256=a.config_sha256,
        common_initialization='same original seed; deterministic LayerNorm adds no random draws',
        old_states_loaded=False,epoch_selection=None,arms=receipts)
    (a.output/'matrix.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
