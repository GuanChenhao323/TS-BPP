"""Run an explicit script on the project SSH host without logging credentials."""
from __future__ import annotations

import sys
from pathlib import Path


import argparse
import shlex
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import paramiko

def connect(credential_file: Path) -> paramiko.SSHClient:
    # Only live SSH operations require Paramiko; offline acquisition tests use
    # fake clients and can run in the existing ML environment without installing it.
    import paramiko

    lines = [line.strip() for line in credential_file.read_text().splitlines() if line.strip()]
    command = next(line for line in lines if line.startswith("ssh "))
    tokens = shlex.split(command)
    target = next(token for token in tokens[1:] if "@" in token)
    username, hostname = target.rsplit("@", 1)
    port = int(tokens[tokens.index("-p") + 1]) if "-p" in tokens else 22
    password = next(line for line in lines if line != command)
    for prefix in ("password:", "Password:", "密码：", "密码:"):
        if password.startswith(prefix):
            password = password[len(prefix):].strip()
            break
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(hostname, port=port, username=username, password=password,
                   look_for_keys=False, allow_agent=False, timeout=20, auth_timeout=20)
    return client


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credentials", type=Path,
                        default=Path(__file__).resolve().parents[2] / "password.txt")
    parser.add_argument("--upload", nargs=2, metavar=("LOCAL", "REMOTE"))
    parser.add_argument("--download", nargs=2, metavar=("REMOTE", "LOCAL"))
    args = parser.parse_args()
    if args.upload and args.download:
        parser.error("Choose upload or download, not both")
    client = connect(args.credentials)
    try:
        if args.upload or args.download:
            with client.open_sftp() as sftp:
                if args.upload:
                    sftp.put(*args.upload)
                else:
                    remote, local = args.download
                    # Protect existing reports and artifacts.
                    with open(local, "xb") as output:
                        sftp.getfo(remote, output)
            return 0
        script = sys.stdin.read()
        if not script.strip():
            parser.error("Provide the explicit remote shell script on stdin")
        stdin, stdout, stderr = client.exec_command("bash -s")
        stdin.write(script)
        stdin.flush()
        stdin.channel.shutdown_write()

        def forward(stream, destination):
            for line in iter(stream.readline, ""):
                destination.write(line)
                destination.flush()

        error_thread = threading.Thread(target=forward, args=(stderr, sys.stderr))
        error_thread.start()
        forward(stdout, sys.stdout)
        error_thread.join()
        return stdout.channel.recv_exit_status()
    finally:
        client.close()


if __name__ == "__main__":
    import paramiko

    try:
        raise SystemExit(main())
    except (paramiko.SSHException, OSError) as exc:
        # Exception strings may contain credential-file contents on parse errors.
        print(f"Remote operation failed: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1)
