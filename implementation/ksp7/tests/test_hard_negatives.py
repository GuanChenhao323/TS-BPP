"""Pure test for tools/ksp7/hard_negatives.py (v7.3 F2 grouping): cosine k-NN of first-frame features, self excluded."""

import importlib.util
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parents[3] / 'tools' / 'ksp7' / 'hard_negatives.py'
_spec = importlib.util.spec_from_file_location('ksp7_hard_negatives', _PATH)
hn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hn)


def test_same_scene_tasks_are_neighbours():
    rng = np.random.default_rng(0)
    scenes = rng.normal(size=(3, 16))
    names, feats = [], []
    for s in range(3):
        for goal in range(3):                       # 3 goals per scene: same first frame up to small noise
            names.append(f'scene{s}_goal{goal}')
            feats.append(scenes[s] + rng.normal(scale=0.01, size=16))
    nb, sim = hn.neighbours_from_features(names, np.stack(feats), k=2)
    for n in names:
        assert n not in nb[n]
        assert all(m.split('_')[0] == n.split('_')[0] for m in nb[n])
    assert np.isinf(np.diag(sim)).all()
