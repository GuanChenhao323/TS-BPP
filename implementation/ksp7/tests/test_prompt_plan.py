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
    # frame list = first frames then (new) event frames in chunk order; all unique
    ev = [e for e in p.event_steps if e >= 0 and e % 20 != 0]      # events on a first frame reuse it (dwell at 120)
    assert list(p.frame_steps[:10]) == list(range(0, 200, 20)) and list(p.frame_steps[10:10 + len(ev)]) == ev
    assert len(set(p.frame_steps.tolist())) == len(p.frame_steps)
    for i in range(p.n):
        assert p.frame_steps[p.post_index[i]] == p.post_steps[i]
        if p.event_steps[i] >= 0:
            assert p.post_steps[i] == p.event_steps[i] and p.frame_steps[p.event_index[i]] == p.event_steps[i]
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


def test_shifted_gripper_event_not_reselected_as_dwell():
    # close at 97 (chunk 4) -> event frame 101 (chunk 5); the arm pauses 95..106 while the fingers close.
    a = demo(close_at=97, open_at=165, dwell=(95, 107))
    ev = event_steps_per_chunk(a, 20, event_offset=4)
    assert ev[4] == 101
    assert ev[5] == -1                       # the actuation pause is not a second key
    p = plan_prompt(a, 20, event_offset=4)
    assert len(set(p.frame_steps.tolist())) == len(p.frame_steps)


def test_dwell_after_covered_span_still_detected():
    a = demo(close_at=97, open_at=165, dwell=(95, 107))
    a[112:116, :3] = 0.0                     # a separate later pause inside chunk 5
    ev = event_steps_per_chunk(a, 20, event_offset=4)
    assert 112 <= ev[5] < 116


def test_event_on_next_first_frame_reuses_frame():
    a = demo(close_at=96, open_at=165, dwell=(0, 0))
    p = plan_prompt(a, 20, event_offset=4)
    assert p.event_steps[4] == 100 and p.event_index[4] == 5 and p.post_index[4] == 5
    assert len(set(p.frame_steps.tolist())) == len(p.frame_steps)


def test_bend_mask_and_subset_rules():
    from ksp7.prompt_plan import bend_mask, subset_mask
    a = np.zeros((5, 20, 10))
    a[0, :, 0] = 1
    a[1, :, 0] = 1
    a[2, :, 1] = 1
    a[3, :, 0] = 0.001
    a[4, :, 1] = 1
    assert bend_mask(a).tolist() == [False, True, True, True, False]
    ev = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0], bool)
    rng = np.random.default_rng(0)
    for rule in ('uniform', 'random', 'events_first', 'nonevents_first'):
        m = subset_mask(rule, 10, ev, 4, rng)
        assert m.sum() == 4 and m[-1]
    assert subset_mask('events_first', 10, ev, 4, rng)[[1, 4, 7]].all()
    assert not subset_mask('nonevents_first', 10, ev, 4, rng)[[1, 4, 7]].any()
    assert np.flatnonzero(subset_mask('greedy', 10, ev, 3, rng, greedy=[5, 2, 8])).tolist() == [2, 5, 9]
