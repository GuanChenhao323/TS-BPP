"""Run one authorized Codex continuation and persist its actual exit status.

This is a child-process supervisor, not a timer. It keeps a result receipt even
if the periodic watcher is restarted while Codex is still working.
"""

import sys
from pathlib import Path

from datetime import datetime, timezone
import json
import os
import subprocess


def process_identity(pid):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        tail = raw[raw.rfind(')') + 2:].split()
        if tail[0] == 'Z':
            return None
        return {'pid': int(pid), 'start_ticks': tail[19],
                'command': Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')[:-1]}
    except (OSError, ValueError, UnicodeError, IndexError):
        return None


def same_process(identity):
    return bool(identity) and process_identity(identity['pid']) == identity


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.new-' + str(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def run_job(job_path):
    job = json.loads(Path(job_path).read_text())
    result_path = Path(job['receipt'])
    record = dict(status='starting', started_utc=datetime.now(timezone.utc).isoformat(),
                  supervisor=process_identity(os.getpid()), event=job['event'])
    if result_path.exists():
        raise FileExistsError('Never execute a continuation job twice')
    atomic_json(result_path, record)
    try:
        with open(job['prompt'], 'rb') as prompt, open(job['log'], 'xb') as log:
            child = subprocess.Popen(job['command'], stdin=prompt, stdout=log, stderr=subprocess.STDOUT,
                                     cwd=job['workspace'])
            record.update(status='running', child=process_identity(child.pid))
            atomic_json(result_path, record)
            code = child.wait()
        record.update(status='exited', exit_code=code)
    except Exception as exc:
        record.update(status='launch_failed', exit_code=None, error=f'{type(exc).__name__}: {exc}')
    finally:
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(result_path, record)
    return 0 if record.get('exit_code') == 0 else 1


if __name__ == '__main__':
    raise SystemExit(run_job(sys.argv[1]))
