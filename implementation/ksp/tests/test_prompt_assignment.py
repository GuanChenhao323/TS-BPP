"""--prompt-assignment (Phase 1d D2b): JSON loading and per-(task, init) lookup; no file = native rule unchanged."""
import importlib.util
import json
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[3] / "tools" / "ksp"


def _load():
    spec = importlib.util.spec_from_file_location("eval_run", TOOLS / "eval_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_assignment_is_none():
    assert _load().load_prompt_assignment(None) is None


def test_assignment_lookup(tmp_path):
    er = _load()
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"t1": {"0": "ep_b", "1": "ep_a"}}))
    a = er.load_prompt_assignment(f)
    uid_to_index = {"ep_a": 0, "ep_b": 1}
    assert er.assigned_prompt_index(a, "t1", 0, uid_to_index) == 1
    assert er.assigned_prompt_index(a, "t1", 1, uid_to_index) == 0
    with pytest.raises(KeyError):
        er.assigned_prompt_index(a, "t2", 0, uid_to_index)
    with pytest.raises(KeyError):
        er.assigned_prompt_index(a, "t1", 5, uid_to_index)
    with pytest.raises(KeyError):
        er.assigned_prompt_index(a, "t1", 0, {"ep_a": 0})
