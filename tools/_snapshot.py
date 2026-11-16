"""Shared tool dependencies copied into a new, self-contained training snapshot."""
from pathlib import Path
import shutil


SHARED_TOOL_FILES = (
    '__init__.py', '_snapshot.py',
    'trainers/__init__.py', 'trainers/train_bpp_formal.py',
    'evaluation/__init__.py', 'evaluation/evaluate_author_bpp.py',
    'checks/__init__.py', 'checks/check_native_policy.py',
    'audits/__init__.py', 'audits/libero_alignment_probe.py',
)


def copy_shared_tools(root, destination):
    """Preserve package paths; the caller records every copied file's hash."""
    for relative in SHARED_TOOL_FILES:
        target = Path(destination) / 'tools' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(root) / 'tools' / relative, target)
