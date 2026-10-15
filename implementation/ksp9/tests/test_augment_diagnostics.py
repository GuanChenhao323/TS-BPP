"""v9 prompt tempo augmentation (ksp9.augment) and offline diagnostics (ksp9.diagnostics)."""
import numpy as np

from ksp9 import augment as A
from ksp9 import diagnostics as G
from ksp9 import world as Wd


def demo(T=200):
    a = np.zeros((T, 10))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    a[:, 9] = -1.0
    a[80:150, 9] = 1.0
    a[:, 0] = 0.01
    return a


def test_augmentations_chunk_like_bpp_and_mark_inserted_chunks():
    a = demo()
    for kind in A.KINDS:
        cp = A.augment(a, kind, np.random.default_rng(1))
        cp.validate()
        assert cp.actions.shape[1:] == (20, 10)
        ins = A.inserted_chunk_mask(cp)
        if kind == 'speed':
            assert not ins.any()                      # slow motion is not inserted redundancy
        else:
            assert ins.any()
        src = A.chunk_source_chunks(cp)
        assert (np.diff(src) >= -2).all() and src.min() >= 0 and src.max() <= 9


def test_pause_inserts_whole_pause_chunks_and_identity_has_none():
    a = demo()
    cp = A.augment(a, 'pause', np.random.default_rng(3), dict(pause_chunks=(2, 2)))
    assert cp.n_chunks == 12
    from ksp.eval import prompt_transforms as pt
    assert not A.inserted_chunk_mask(pt.chunk_identity(a)).any()


def test_sample_respects_probability_and_max_steps():
    a = demo()
    rng = np.random.default_rng(0)
    kinds = [A.sample(a, rng)[1]['kind'] for _ in range(400)]
    frac = np.mean([k != 'none' for k in kinds])
    assert 0.4 < frac < 0.6
    cp, rec = A.sample(a, np.random.default_rng(0), dict(p_aug=1.0, kinds=('pause',), weights=(1.0,), max_steps=200))
    assert cp is None and rec['reason'] == 'over max_steps'
    no_grasp = demo(); no_grasp[:, 9] = -1
    cp, rec = A.sample(no_grasp, np.random.default_rng(0), dict(p_aug=1.0, kinds=('retry',), weights=(1.0,)))
    assert cp is None and rec['kind'] == 'none'


def test_train_ranges_differ_from_eval():
    """Spec §5.2: training parameters must not equal the eval conditions (eval: pause_long 5-8 s x2, speed 0.5,
    retry 1.5 s)."""
    c = A.DEFAULT_AUG
    assert c['pause_chunks'][1] * c['chunk'] / 20.0 < 5.0
    assert max(c['retry_seconds']) < 1.5
    assert c['speed_range'][0] >= 0.5


def test_boundary_recall_precision_and_jaccard():
    r = G.recall_precision([3, 8, 15], [4, 9])
    assert r['tp'] == 2 and r['recall'] == 1.0 and abs(r['precision'] - 2 / 3) < 1e-12
    assert G.boundary_jaccard([3, 8], [3, 9]) == 1.0
    assert abs(G.boundary_jaccard([3, 8], [3, 12]) - 1 / 3) < 1e-12
    assert G.boundary_jaccard([], []) == 1.0
    assert G.map_boundaries([2, 5], [0, 1, 1, 1, 2, 3, 3]) == [1, 3]


def test_teacher_boundaries_from_world_track():
    from ksp7.world import WorldTrack
    T = 170
    a = np.zeros((T, 10)); a[:, 3:9] = [1, 0, 0, 0, 1, 0]; a[:, 9] = -1.0; a[60:140, 9] = 1.0
    w = WorldTrack(np.zeros((T, 2, 3)), np.tile([1.0, 0, 0, 0], (T, 2, 1)), np.zeros((T, 2), bool), np.zeros((T, 0)))
    w.held[62:142, 0] = True
    for t in range(62, T):
        w.obj_pos[t, 0, 0] = min(0.2, 0.2 * (t - 62) / 78)
    b = G.teacher_boundary_chunks(w, a)
    assert len(b) >= 1 and all(0 < x < 9 for x in b)


def test_k_histogram_attention_mass_and_gates():
    h = G.k_histogram([2, 2, 3, 5])
    assert h['median'] == 2.5 and h['hist']['2'] == 2
    att = np.array([[0.1, 0.4, 0.1], [0.2, 0.2, 0.2]])
    assert abs(G.inserted_attention_mass(att, np.array([False, True, False])) - (0.4 / 0.6 + 1 / 3) / 2) < 1e-12
    ga = G.gate_a(dict(K_median_chain=5, K_median_combination=3, jaccard=0.85, recall=0.9, k_acc=0.85, overshoot=0.1))
    assert ga['passed']
    gb = G.gate_b(dict(clean=20.0, bpp_clean_2ep=21.0, beta=0.05, inserted_mass=0.05, overshoot=0.1, step_time_ratio=1.1))
    assert not gb['passed'] and not gb['checks']['beta'] and 'note' in gb


def test_world_mask_fill_numpy():
    img = np.zeros((3, 32, 32)); img[0] = 1.0
    img[:, 10:12, 10:12] = 0.5                           # "robot" pixels
    mask = np.zeros((32, 32), bool); mask[10:12, 10:12] = True
    out = Wd.fill_masked_np(img, mask, dilate_px=7, ref_px=256)    # radius round(7*32/256) = 1
    assert Wd.dilation_radius(32) == 1 and Wd.dilation_radius(256) == 7 and Wd.dilation_radius(224) == 6
    assert np.allclose(out[:, 9:13, 9:13], np.array([1.0, 0.0, 0.0])[:, None, None])   # unmasked mean = background
    assert np.allclose(out[:, :8], img[:, :8])
    lit = Wd.fill_masked_np(img, mask, fill='image_mean')
    assert lit[0, 10, 10] < 1.0
    big = Wd.resize_mask_np(np.eye(4, dtype=bool), (8, 8))
    assert big.shape == (8, 8) and big[0, 0] and big[1, 1] and not big[0, 2]
