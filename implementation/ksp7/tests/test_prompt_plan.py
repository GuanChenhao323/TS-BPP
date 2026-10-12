"""Pure tests for ksp7.prompt_plan (event-frame rule, post frames, frame bookkeeping, changepoint feature)."""

import numpy as np

from ksp7.prompt_plan import event_steps_per_chunk, plan_prompt


def demo(T=200, close_at=85, open_at=165, dwell=(120, 130)):
    a = np.zeros((T, 10))
    a[:, 0] = 0.01
    a[dwell[0]:dwell[1], :3] = 0.0
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    a[:, 9] = -1.0
    a[close_at:open_at, 9] = 1.0
    return a


def test_event_rule_gripper_then_dwell():
    a = demo()
    ev = event_steps_per_chunk(a, 20, event_offset=0)
    assert ev[4] == 85 and ev[8] == 165            # gripper sign changes
    assert ev[6] == 120                            # dwell (zero speed) inside chunk 6
    assert ev[0] == -1 and ev[1] == -1


def test_event_offset_clipped_to_sequence():
    a = demo(close_at=199, open_at=200)
    ev = event_steps_per_chunk(a, 20, event_offset=4)
    assert ev[9] == 199


def test_plan_bookkeeping():
    a = demo()
    p = plan_prompt(a, 20, event_offset=0)
    assert p.n == 10
    assert list(p.first_steps) == list(range(0, 200, 20))
    # frame list = first frames then event frames in chunk order
    ev = [e for e in p.event_steps if e >= 0]
    assert list(p.frame_steps[:10]) == list(range(0, 200, 20)) and list(p.frame_steps[10:10 + len(ev)]) == ev
    for i in range(p.n):
        assert p.frame_steps[p.post_index[i]] == p.post_steps[i]
        if p.event_steps[i] >= 0:
            assert p.post_steps[i] == p.event_steps[i] and p.event_index[i] >= 10
        elif i + 1 < p.n:
            assert p.post_steps[i] == p.first_steps[i + 1]
    assert p.post_steps[-1] == 199 or p.event_steps[-1] >= 0
    assert p.chunk_actions.shape == (10, 20, 10)
    assert p.changepoint.shape == (10,) and np.isfinite(p.changepoint).all()


def test_partial_last_chunk_zero_padded():
    a = demo(T=187)
    p = plan_prompt(a, 20)
    assert p.n == 10
    assert np.all(p.chunk_actions[-1, 7:] == 0)
    assert p.frame_steps[p.post_index[-1]] == 186 or p.event_steps[-1] >= 0


def test_no_events():
    a = demo()
    p = plan_prompt(a, 20, use_events=False)
    assert (p.event_steps == -1).all() and len(p.frame_steps) == 11   # n first frames + last step
    meta = p.as_metadata()
    assert meta['ksp7_n'][0] == 10 and meta['ksp7_post_index'].shape == (10,)
