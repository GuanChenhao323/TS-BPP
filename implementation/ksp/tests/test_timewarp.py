import numpy as np
import pytest

from ksp.data import timewarp as tw


def random_actions(T, seed=0, rot_scale=0.05):
    rng = np.random.default_rng(seed)
    a = np.zeros((T, 10))
    a[:, :3] = rng.normal(0, 0.01, (T, 3))
    aa = rng.normal(0, rot_scale, (T, 3))
    a[:, 3:9] = tw.matrix_to_rot6d(tw.axis_angle_to_matrix(aa))
    a[:, 9] = np.where(np.arange(T) > T // 2, 1.0, -1.0)
    return a


def test_rotation_roundtrip():
    rng = np.random.default_rng(1)
    for scale in (1e-8, 1e-3, 0.5, 3.1):
        aa = rng.normal(0, 1, (50, 3))
        aa = aa / np.linalg.norm(aa, axis=-1, keepdims=True) * scale
        m = tw.axis_angle_to_matrix(aa)
        back = tw.matrix_to_axis_angle(m)
        np.testing.assert_allclose(tw.axis_angle_to_matrix(back), m, atol=1e-6)
        np.testing.assert_allclose(tw.rot6d_to_matrix(tw.matrix_to_rot6d(m)), m, atol=1e-9)


def test_identity_warp_reproduces_chunks():
    a = random_actions(137)
    w, f = tw.warp_actions(a, tw.identity_spec(137))
    np.testing.assert_allclose(w, a, atol=1e-6)
    np.testing.assert_array_equal(f, np.arange(137))
    ca, cf = tw.chunk_warped(w, f, 20)
    assert ca.shape == (7, 20, 10)
    np.testing.assert_array_equal(cf, np.arange(7) * 20)
    np.testing.assert_allclose(ca.reshape(-1, 10)[:137], a, atol=1e-6)
    assert np.all(ca.reshape(-1, 10)[137:] == 0)


@pytest.mark.parametrize("speed", [0.25, 0.5, 0.7, 1.3, 2.0, 2.5, 4.0])
def test_global_speed_preserves_displacement_and_rotation(speed):
    a = random_actions(200, seed=2)
    w, f = tw.warp_actions(a, tw.global_speed_spec(200, speed))
    np.testing.assert_allclose(tw.integrate_positions(w)[-1], tw.integrate_positions(a)[-1], atol=1e-5)
    np.testing.assert_allclose(tw.compose_all_rotations(w), tw.compose_all_rotations(a), atol=1e-4)
    expected = int(np.ceil(200 / speed))
    assert abs(len(w) - expected) <= 1
    assert np.all(np.diff(f) >= 0) and f[0] == 0 and f[-1] <= 199


def test_speedup_then_slowdown_approximately_restores_positions():
    a = random_actions(240, seed=3)
    fast, _ = tw.warp_actions(a, tw.global_speed_spec(240, 2.0))
    slow, _ = tw.warp_actions(fast.astype(np.float64), tw.global_speed_spec(len(fast), 0.5))
    assert len(slow) == 240
    np.testing.assert_allclose(tw.integrate_positions(slow)[-1], tw.integrate_positions(a)[-1], atol=1e-5)
    # trajectory shape preserved at the coarse level
    np.testing.assert_allclose(tw.integrate_positions(slow)[1::2], tw.integrate_positions(a)[1::2], atol=0.05)


def test_pauses_and_offset():
    a = random_actions(100, seed=4)
    spec = tw.WarpSpec(boundaries=[0, 100], speeds=[1.0], pauses=[(50, 30)], offset=7)
    w, f = tw.warp_actions(a, spec)
    assert len(w) == 100 + 30 - 7
    pause = w[50 - 7:80 - 7]
    assert np.allclose(pause[:, :3], 0)
    np.testing.assert_allclose(tw.rot6d_to_matrix(pause[:, 3:9]), np.broadcast_to(np.eye(3), (30, 3, 3)), atol=1e-6)
    assert np.all(pause[:, 9] == a[50, 9])
    assert np.all(f[50 - 7:80 - 7] == 50)
    np.testing.assert_allclose(tw.integrate_positions(w)[-1], tw.integrate_positions(a[7:])[-1], atol=1e-5)


def test_sampled_specs_are_valid_and_deterministic():
    for seed in range(50):
        T = int(np.random.default_rng(seed).integers(40, 400))
        s1 = tw.sample_warp_spec(T, np.random.default_rng(seed))
        s2 = tw.sample_warp_spec(T, np.random.default_rng(seed))
        assert s1 == s2
        s1.validate(T)
        a = random_actions(T, seed=seed)
        w, f = tw.warp_actions(a, s1)
        assert len(w) == len(f) > 0
        assert np.all(np.diff(f) >= 0)
        assert np.isfinite(w).all()


def test_delete_chunks():
    np.testing.assert_array_equal(tw.delete_chunks(6, [1, 4]), [0, 2, 3, 5])


def test_unit_speed_is_exact_identity_inside_segments():
    a = random_actions(150, seed=7)
    spec = tw.WarpSpec(boundaries=[0, 40, 90, 150], speeds=[1.0, 1.0, 1.0])
    w, f = tw.warp_actions(a, spec)
    np.testing.assert_allclose(w, a, atol=1e-6)
    np.testing.assert_array_equal(f, np.arange(150))


def test_fractional_speed_length_and_monotone_frames():
    a = random_actions(100, seed=8)
    w, f = tw.warp_actions(a, tw.global_speed_spec(100, 0.7))
    assert len(w) == int(np.ceil(100 / 0.7))
    assert np.all(np.diff(f) >= 0) and f[-1] == 99
