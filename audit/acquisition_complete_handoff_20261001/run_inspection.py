"""Run the read-only handoff audit with the existing local training inspector."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
project = here.parents[1]
inspector = project / 'tools/inspect_formal_training.py'
source = inspector.read_text()
script = (here / 'inspect_remote.sh').read_text()
needle = 'from inspect_formal_training import inspect_runs, state_identity'
assert script.count(needle) == 1
injected = (
    "inspector_namespace = {'__name__': 'handoff_training_inspector'}\n"
    f"exec(compile({source!r}, 'inspect_formal_training.py', 'exec'), inspector_namespace)\n"
    "inspect_runs = inspector_namespace['inspect_runs']\n"
    "state_identity = inspector_namespace['state_identity']"
)
script = script.replace(needle, injected)
command = [sys.executable, str(project / 'tools/remote_exec.py')]
result = subprocess.run(command, input=script, text=True, capture_output=True, timeout=120)
receipt = {
    'command': [sys.executable, str(Path(__file__).resolve())],
    'transport_command': command,
    'finished_utc': datetime.now(timezone.utc).isoformat(),
    'remote_script_sha256': hashlib.sha256(script.encode()).hexdigest(),
    'inspector_source_sha256': hashlib.sha256(source.encode()).hexdigest(),
    'exit_code': result.returncode,
    'stderr': result.stderr,
    'initial_probe': 'Plain remote import unavailable: inspector is local and normally sent by the existing watcher; supplied in memory without deploying files.',
}
with (here / 'execution.json').open('x') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
if result.returncode:
    sys.stderr.write(result.stderr)
    raise SystemExit(result.returncode)
snapshot = json.loads(result.stdout)
assert snapshot['status'] == 'verified'
output = here / 'remote_snapshot.json'
# The initial failed import left this task's own empty redirect target.
assert not output.exists() or output.stat().st_size == 0
output.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'status': snapshot['status'], 'output': str(output),
                  'coverage': snapshot['coverage'], 'usage_bytes': snapshot['usage_bytes']}, ensure_ascii=False))
