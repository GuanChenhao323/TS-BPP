"""Verify and select the newest complete native epoch state for one run."""

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from tools.training.cache import write
from tools.training.config import require


def main():
    from omegaconf import OmegaConf
    from tsbpp.epoch_resume import configuration_identity, published_state_position, verify_state_directory
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); run=a.run.resolve()
    OmegaConf.register_new_resolver('eval',eval,replace=True)
    cfg=OmegaConf.load(run/'resolved_config.yaml')
    import json
    world=json.loads((run/'preparation.json').read_text())['world_size']
    paths=[p for p in (run/'training_state').glob('epoch_*') if published_state_position(p.name) is not None]
    require(paths,'No published complete epoch state; create a new run to restart from initialization')
    latest=max(paths,key=lambda p:published_state_position(p.name))
    record=verify_state_directory(latest,identity=configuration_identity(cfg,world),output_dir=run,world_size=world)
    stop=cfg.training_state.stop_after_epoch or cfg.training.num_epochs
    complete=record['next_epoch']==stop and record['boundary']=='after_validation_ema_restore_and_counters'
    require(record['next_epoch']<stop or complete,'Stored state is beyond the requested stop condition')
    write(a.out,dict(path=str(latest),training_complete=complete,next_epoch=record['next_epoch']))


if __name__=='__main__': main()
