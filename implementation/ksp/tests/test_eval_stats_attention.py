import numpy as np

from ksp.eval import attention as at
from ksp.eval import stats as st


def test_bootstrap_ci_contains_mean_and_strata():
    rng = np.random.default_rng(0)
    x = (rng.random(400) < 0.7).astype(float)
    r = st.bootstrap_mean_ci(x, n_boot=2000, seed=1)
    assert r["lo"] <= r["mean"] <= r["hi"] and r["hi"] - r["lo"] < 0.12
    strata = np.repeat(np.arange(10), 40)
    r2 = st.bootstrap_mean_ci(x, strata=strata, n_boot=2000, seed=1)
    assert r2["stratified"] and abs(r2["mean"] - r["mean"]) < 1e-12
    s = st.success_summary([1, 0, 1, 1], n_boot=100)
    assert s["successes"] == 3 and s["trials"] == 4


def test_paired_diff_and_matching():
    a = [dict(task_uid="t", init_index=i, prompt_episode_uid="e", success=i % 2 == 0) for i in range(20)]
    b = [dict(task_uid="t", init_index=i, prompt_episode_uid="e", success=True) for i in range(20)]
    b.append(dict(task_uid="t", init_index=99, prompt_episode_uid="e", success=True))
    pairs = st.match_pairs(a, b, ("task_uid", "init_index", "prompt_episode_uid"))
    assert len(pairs) == 20
    d = st.paired_bootstrap_diff([float(x["success"]) for x, _ in pairs], [float(y["success"]) for _, y in pairs],
                                 n_boot=2000)
    np.testing.assert_allclose(d["mean"], 0.5)
    assert d["discordant_b_only"] == 10 and d["discordant_a_only"] == 0 and d["lo"] > 0.2


def test_spearman_and_slope():
    x = np.arange(10)
    assert abs(st.spearman(x, x ** 3) - 1) < 1e-12
    assert abs(st.spearman(x, -x) + 1) < 1e-12
    np.testing.assert_allclose(st.rankdata([3, 1, 3, 2]), [3.5, 1, 3.5, 2])
    np.testing.assert_allclose(st.slope(x, 2 * x + 1), 2)
    assert np.isnan(st.spearman([1, 1, 1], [1, 2, 3]))


def test_unpaired_diff():
    r = st.unpaired_bootstrap_diff([0, 0, 0, 1], [1, 1, 1, 0], n_boot=500)
    np.testing.assert_allclose(r["diff"], 0.5)


def test_reduce_attention_shapes_and_sink():
    rng = np.random.default_rng(0)
    L, B, H, Q, K = 6, 3, 8, 10, 7
    full = rng.random((L, B, H, Q, K + 4))
    full /= full.sum(-1, keepdims=True)
    no_sink = full[..., 4:]
    per5 = at.reduce_cross_attention(no_sink)
    per4 = at.reduce_cross_attention(no_sink.mean(axis=2))
    np.testing.assert_allclose(per5, per4)
    assert per5.shape == (B, K)
    sink = 1 - per5.sum(axis=1)
    np.testing.assert_allclose(sink, full[-1][..., :4].sum(-1).mean(axis=(1, 2)))


def test_columns_to_chunks_identity_and_ksp_map():
    pc = np.array([[0.1, 0.2, 0.3, 0.0, 0.0]])
    np.testing.assert_allclose(at.columns_to_chunks(pc, 3), [[0.1, 0.2, 0.3]])
    pc = np.array([[0.1, 0.1, 0.2, 0.2, 0.05]])
    idx = np.array([1, 1, 4, 4, 6])
    np.testing.assert_allclose(at.columns_to_chunks(pc, 7, idx), [[0, 0.2, 0, 0, 0.4, 0, 0.05]])
    np.testing.assert_allclose(at.readout_to_chunks([0.3, 0.7], [2, 5], 6), [0, 0, 0.3, 0, 0, 0.7])


def test_call_summary_and_scores():
    a = np.array([0.1, 0.5, 0.2, 0.0])
    s = at.call_summary(a, sink_mass=0.2, event_mask=np.array([0, 1, 0, 0], bool), source_chunks=np.array([0, 0, 1, 1]))
    assert s["argmax"] == 1 and s["argmax_source_chunk"] == 0
    np.testing.assert_allclose(s["event_mass_frac"], 0.5 / 0.8)
    sc = at.per_chunk_scores([np.array([[1.0, 1.0, 0.0], [0.0, 2.0, 2.0]]), np.array([[0.0, 0.0, 4.0]])])
    np.testing.assert_allclose(sc, [1 / 6, 2 / 6, 3 / 6])
    np.testing.assert_allclose(at.event_mass_fraction(np.array([[1.0, 3.0]]), np.array([False, True])), [0.75])


def test_summarize_belief_calls_maps_keys_to_chunks():
    from ksp.eval.attention import summarize_belief_calls
    kept = [0, 3, 4, 8]
    b = [np.array([0.7, 0.2, 0.1, 0.0]), np.array([0.1, 0.1, 0.2, 0.6]), np.array([0.25, 0.25, 0.25, 0.25])]
    q = [np.array([0.1, 0.6, 0.2, 0.1]), np.array([0.0, 0.0, 0.0, 1.0]), np.array([0.4, 0.3, 0.2, 0.1])]
    out = summarize_belief_calls([0, 12, 24], q, b, kept, 10)
    assert out["b"].dtype == np.float16 and out["b"].shape == (3, 10) and out["q0"].shape == (3, 10)
    np.testing.assert_allclose(out["b"][1, kept].astype(float), b[1], atol=1e-3)
    assert np.all(out["b"][:, [1, 2, 5, 6, 7, 9]] == 0)
    np.testing.assert_array_equal(out["argmax_key"], [0, 3, 0])
    np.testing.assert_array_equal(out["argmax_chunk"], [0, 8, 0])
    np.testing.assert_array_equal(out["q0_argmax_key"], [1, 3, 0])
    np.testing.assert_array_equal(out["q0_argmax_chunk"], [3, 8, 0])
    np.testing.assert_allclose(out["entropy"][2], np.log(4), rtol=1e-6)
    assert out["entropy"][0] < out["entropy"][2] and out["q0_entropy"][1] == 0
    np.testing.assert_array_equal(out["t"], [0, 12, 24])
    np.testing.assert_array_equal(out["K"], [4, 4, 4])
    assert "mapping_error" not in out
    # identity mapping when no kept indices and K == n; mismatch -> NaN rows + error note, argmax_key still logged
    ident = summarize_belief_calls([0], [np.ones(10) / 10], [np.eye(10)[6]], None, 10)
    assert ident["argmax_chunk"][0] == 6
    bad = summarize_belief_calls([0, 5], [np.ones(3) / 3, np.ones(4) / 4], [np.eye(3)[2], np.eye(4)[1]], kept, 10)
    assert np.isnan(bad["b"][0].astype(float)).all() and bad["argmax_chunk"][0] == -1 and bad["argmax_key"][0] == 2
    assert bad["argmax_chunk"][1] == 3 and "1 of 2" in bad["mapping_error"]
    empty = summarize_belief_calls([], [], [], kept, 10)
    assert empty["b"].shape == (0, 10)
