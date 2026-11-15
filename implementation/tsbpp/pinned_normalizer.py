"""Read an explicitly selected training normalizer after checking its content."""
import hashlib
from pathlib import Path
import pickle


def load_pinned_normalizer(path, sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError('Pinned normalizer content changed')
    return pickle.loads(raw)
