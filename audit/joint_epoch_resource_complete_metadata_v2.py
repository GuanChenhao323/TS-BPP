"""Finish only unmeasured CPU metadata and plot immutable prior observations."""
import gc
import importlib.metadata
import hashlib
import json
from pathlib import Path
from audit_joint_epoch_resources import ResourceObserver,canonical_metadata_experiment,validate_epoch_events,render
audit=Path('/data/guanchenhao/ts_bpp/audit/joint_epoch_resources_20261003_v1')
out=audit/'supplement_v2'
assert not out.exists()
out.mkdir()
raw=audit/'results/report.json'
expected='34d833defaa6fd8783d53e89797da11404253d3479ad6994cf69141ac8564dc1'
actual=hashlib.sha256(raw.read_bytes()).hexdigest()
if actual!=expected:
    raise ValueError('Original failed report differs from reviewed pinned receipt')
prior=json.loads(raw.read_text())
if prior['status']!='failed':
    raise ValueError('Require preserved original failed terminal report')
report=dict(runtime_versions={name:importlib.metadata.version(name) for name in ('torch','accelerate','numpy','h5py','psutil','matplotlib','diffusers')},status='running_metadata_supplement',formal_training=False,gpu_used=False,
    prior_report_sha256=actual,expected_prior_report_sha256=expected,
    original_terminal_status=prior['status'],original_error=prior['error'],
    additional_optimizer_updates=0,workspace=prior['workspace'],
    interpretation='Prior workspace completed13 epochs; original audit failed. Conditional Adam state steps need not all equal total updates.',
    native_checkpoint_deviation='Final epoch unconditionally wrote latest.ckpt despite save_last_ckpt=False. No workspace rerun or save-hook override.')
def save():
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='ascii')
observer=ResourceObserver()
report['canonical_metadata']=dict(status='running',events=observer.events)
save()
try:
    validate_epoch_events(report['workspace']['events'])
    report['workspace']['counter_reinterpretation']='passed explicit resets, scheduler, raw validation and conditional Adam state bounds; not a successful original audit exit'
    report['canonical_metadata']=canonical_metadata_experiment(observer)
    gc.collect()
    report['canonical_metadata']['after_fixture_cleanup']=observer.snapshot('after_fixture_return_and_gc',13,observer.accelerator())
    report['status']='completed_observation_with_preserved_original_failure'
    render(report,out/'epoch_resources.png')
    save()
except Exception as error:
    report.update(status='failed_metadata_supplement',error=type(error).__name__+': '+str(error));save();raise
