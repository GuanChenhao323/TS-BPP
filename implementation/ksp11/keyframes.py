"""KSP v11 key-frame bookkeeping without torch (spec §1.2, §2.1, §2.4, §2.6, §3.2; brief §2).

Candidates C (one list per prompt, deterministic given the rng):
    grasp / release   gripper close / open onset steps of the SOURCE demo (gripper_event_steps: kf_event_rule v11_1 =
                      gripper_events_v111 - re-open by kf_grip_open_frac of the grasp's opening + the kf_grip_min_dwell
                      pair filter (v11.1b) - or v11_0 = ksp.eval.oracle_events' zig-zag hysteresis delta, onset
                      back-tracking); the native 20 Hz frame of the source demo is read (is_native).
    transit_start / transit_end   per maximal Stage 0 transit run s..e of the (augmented) prompt: chunk s and chunk
                      e + 1 (e at the very end); the prompt's own 1 Hz frame of that chunk.
    first / last      chunk 0 / chunk n - 1 (1 Hz frames).
    random            kf_random chunks drawn uniformly from the chunks no other candidate uses (1 Hz frames); the rng
                      is the dataset rng at training and sha256(prompt uid) at evaluation (seed bytes in the
                      ksp11_kf block, rng_from_seed).
    Dedup by FRAME identity (native step or 1 Hz chunk frame), priority grasp/release > transit > first/last > random:
    a native event frame and the 1 Hz frame of the same chunk are different frames and both stay.
Candidate record: dict(kind, step (source-demo step of a native frame, else None), chunk (prompt chunk), p (world
coordinate k + rho of that chunk; a transit end takes the next plateau's integer), transit (run index or None),
is_native, event (index into the event list or None)).
Footprints F (C, P) (v11.1, spec §2.9; mode 'v11_1'): per transit run s..e the per-step world change
D_i = |Ep_{i+1} - Ep_i| (row i of the (n - 1, P) change matrix = chunk frames i -> i + 1); F_early = D_{s-1} + D_s (where
the object left), F_late = D_{e-1} + D_e (where it arrived), rows outside 0..n-2 dropped; transit_start -> F_early of its
run, transit_end -> F_late, grasp -> F_early of the first run starting at or after its chunk (none: the last run), release
-> F_late of the last run ending at or before its chunk (none: the first run); first / last / random, a prompt without
runs and a footprint without any change -> uniform 1 / P. No floor; sum-normalised (footprint_hat: max-normalised F^ for
the omega logits; upsample_footprint: 14 x 14 -> 28 x 28 nearest). mode 'v11_1b' (v11.1b footprint_rule, the default):
transit kinds as v11_1, grasp / release from the change rows of their own gripper hold (hold_pairs: grasp chunk c_g ..
release chunk c_r, exponentially weighted towards the hold's start / end with footprint_tau_hold) instead of the
nearest run. mode 'v11_0' = the v11.0 rule (corr: learned): transit candidates only, the summed change over [s - 1, e],
floored at 0.1 x max.
Destination candidates (v11.1b, DST_KINDS = release / transit_end; corr_dst_frame run_start): their correspondence key
frame is a PROMPT 1 Hz frame from before the object arrives (corr_key_chunk: a release -> its hold's grasp chunk, a
transit_end -> its run's start) and their auxiliary target the object's next-rest pixel (corr_dst_target next_rest).
Budget: every frame of a prompt is pooled 14 x 14 -> 7 x 7 when the total key-frame token count (agentview + wrist)
exceeds patch_budget (all-or-nothing per prompt).
Also: the numpy twins of the 2-D sinusoidal PE, the patch centres, the explicit-slot selection rule, and the fixed-size
ksp11_kf event block shared by the training dataset and the evaluation accessor; v11.2 (readout_offset) the numpy twins
of the readout's Fourier features and of the end-effector offset block (fourier2d_np, offset_features_np); v12 (brief
M6) the soft slot selection, the gate target / loss, the servo features phi and the epsilon coefficient; v13 (brief M7)
the progress-indexed selection (select_next_np, select_explicit_next_np), the servo's active key state / phi
(servo_active_np, servo_features_v13_np), the raw gripper width and the L_servo target / loss; v14 (brief M10) the
back-projection of a pixel onto a horizontal plane (backproject_np = spatial.backproject_plane), the metric servo's phi /
direction (servo_features_v14_np), its rotation and shift on the servo dims (servo_rotate_np, servo_shift_v14_np) and
servo_loss_np on the servo dims over the valid rows; v14 servo_z_at (brief M11) the per-candidate servo point
(servo_cand_points: the event-step end effector of a native candidate under 'event', the chunk's otherwise), the training
check of the block's ee_events against the labels (ee_events_label_err); v14 servo_point (brief M12) the point rule of
the active candidate's correspondence that the servo back-projects (corr_point_np: soft / hard / local3 / local5 /
prior5, numpy twin of matcher.corr_point); v17 (brief M15) the point-to-point rule p2p (p2p_query_idx_np /
p2p_query_patch_np: the prompt key frame's patch under a candidate's own point; p2p_q_np: that one patch's similarity
distribution over the current frame; p2p_point_np) and the anchor-frame edit of the current ee_pos token
(ee_frame_edit_np).
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ksp.eval import oracle_events as OE
from ksp10 import layout as LY10                    # pure numpy (frequency tables)

KINDS = ('grasp', 'release', 'transit_start', 'transit_end', 'first', 'last', 'random', 'query')
KIND_INDEX = {k: i for i, k in enumerate(KINDS)}
EXPLICIT_KINDS = ('grasp', 'release', 'transit_start', 'transit_end')     # one explicit slot each (+ random summary)
NATIVE_KINDS = ('grasp', 'release')
PRIORITY = dict(grasp=0, release=0, transit_start=1, transit_end=1, first=2, last=2, random=3)
EVENT_KIND = dict(close='grasp', open='release')
N_KF_MAX = 8                       # brief §6: gripper events per prompt in the ksp11_kf block (padded, valid mask)
GRID_FULL, GRID_POOL = 14, 7


def type_index(kind: str) -> int:
    return KIND_INDEX[kind]


# ------------------------------------------------------------------------------------------------ gripper events
EVENT_RULES = ('v11_1', 'v11_0')        # v11.1b kf_event_rule: the robust detector | the v11.0 zig-zag hysteresis
ONSET_FRACTION = 0.25                   # = oracle_events.gripper_events_from_width's onset_fraction (back-tracking tol)
# v11_1 open onset: the back-tracking reference is the minimum width over the last OPEN_ONSET_WINDOW native steps (one
# 20 Hz chunk) before the detection, not the minimum since the close: after a sub-threshold rise (a slip / rotation in
# the fingers) the onset is the start of the REAL opening, not the slip (with the global minimum it would be the slip).
# Holds shorter than the window give the oracle's onset exactly.                                     # FABLE-REVIEW
OPEN_ONSET_WINDOW = 20


def _event_args(delta, open_frac, min_dwell, onset_window) -> Tuple[float, float, int, int]:
    d, f = float(delta), float(open_frac)
    if not (math.isfinite(d) and d > 0):
        raise ValueError(f'gripper event delta must be a finite number > 0, got {delta!r}')
    if not 0.0 <= f <= 1.0:
        raise ValueError(f'gripper event open_frac must be in [0, 1], got {open_frac!r}')
    if isinstance(min_dwell, bool) or int(min_dwell) != min_dwell or int(min_dwell) < 0:
        raise ValueError(f'gripper event min_dwell must be an integer >= 0 (native steps), got {min_dwell!r}')
    if isinstance(onset_window, bool) or int(onset_window) != onset_window or int(onset_window) < 1:
        raise ValueError(f'gripper event onset_window must be an integer >= 1, got {onset_window!r}')
    return d, f, int(min_dwell), int(onset_window)


def gripper_events_v111_raw(width, delta: float = 0.01, open_frac: float = 0.5, *,
                            onset_window: int = OPEN_ONSET_WINDOW) -> List[dict]:
    """The v11_1 detections BEFORE the pair filter: [dict(step = onset, kind 'grasp' | 'release', detected_at)], time
    order, alternating (state 'open' initially: no release before the first grasp).
    Close: the zig-zag rule of oracle_events (running max `hi` since the last event; detected at the first t with
    w[t] <= hi - delta; onset = the last step <= t with w >= hi - ONSET_FRACTION delta); the grasp's open plateau
    w_open = hi at the detection; then lo = w[t] and the running minimum (the grasp width).
    Open: detected at the first t with w[t] >= lo + max(delta, open_frac (w_open - lo)) - the gripper must re-open by at
    least open_frac of the way from the grasp width back to the plateau it closed from (a 1-2 cm slip of a 3 cm object
    is no release; a width that never gets that high gives no event); onset = the last step s in [a, t] with
    w[s] <= min(w[a..t]) + ONSET_FRACTION delta, a = max(close detection, t - onset_window); then hi = w[t].
    Pure numpy; the running max / min update before the tests exactly as oracle_events."""
    w = np.asarray(width, np.float64).reshape(-1)
    d, f, _, win = _event_args(delta, open_frac, 0, onset_window)
    out: List[dict] = []
    if len(w) == 0:
        return out
    tol = ONSET_FRACTION * d
    closed = False
    hi = lo = w[0]
    w_open, t_close = hi, 0
    for t in range(1, len(w)):
        x = w[t]
        hi, lo = max(hi, x), min(lo, x)
        if not closed and x <= hi - d:
            onset = next(s for s in range(t, -1, -1) if w[s] >= hi - tol)
            out.append(dict(step=int(onset), kind='grasp', detected_at=int(t)))
            closed, w_open, lo, t_close = True, hi, x, t
        elif closed and x >= lo + max(d, f * (w_open - lo)):
            a = max(t_close, t - win)
            base = w[a:t + 1].min()
            onset = next(s for s in range(t, a - 1, -1) if w[s] <= base + tol)
            out.append(dict(step=int(onset), kind='release', detected_at=int(t)))
            closed, hi = False, x
    # End-of-trace release (Fable 2026-10-19 on K11_P0c_events: 14 / 6 220 chain_train demos end while the gripper is
    # still opening after the commanded release, before open_frac of the way): still closed at the last frame and the
    # width already >= delta above its minimum over the last onset_window steps AND still rising over the last 3 steps ->
    # a release with the usual onset back-tracking (detected_at = the last frame). A trace that ends in a hold, or on
    # a slip that plateaued, gives no event.
    t = len(w) - 1
    if closed and t > 0:
        a = max(t_close, t - win)
        base = w[a:t + 1].min()
        rising = w[t] - w[max(a, t - 3)] >= tol                   # still opening over the last 3 steps (a slip that
        if w[t] >= base + d and rising:                           # plateaued earlier is not a release)
            onset = next(s for s in range(t, a - 1, -1) if w[s] <= base + tol)
            out.append(dict(step=int(onset), kind='release', detected_at=int(t), end_of_trace=True))
    return out


def pair_filter(events: Sequence[Tuple[int, str]], min_dwell: int) -> List[Tuple[int, str]]:
    """v11_1 pair filter on the ONSET steps: repeatedly, scanning from the earliest, drop an adjacent pair (event_i,
    event_i+1) of opposite kinds whose onsets differ by < min_dwell steps (a re-grip = (release, grasp), a failed /
    bounced grasp = (grasp, release)); after a removal the scan restarts from the first event (a removal can make two
    new neighbours). min_dwell 0 = no filter. Removing adjacent opposite pairs keeps the alternation.
    Onset-to-onset includes the movement itself: a full 10-step close held 4 steps is 14 steps apart (kept at the
    default 10), a 3-step bounce held 4 steps 7 (dropped); event_rule_stats shows the raw pairs.      # FABLE-REVIEW"""
    ev = [(int(s), str(k)) for s, k in events]
    m = int(min_dwell)
    if m <= 0:
        return ev
    i = 0
    while i + 1 < len(ev):
        (s0, k0), (s1, k1) = ev[i], ev[i + 1]
        if k0 != k1 and s1 - s0 < m:
            del ev[i:i + 2]
            i = 0
        else:
            i += 1
    return ev


def gripper_events_v111(width, delta: float = 0.01, open_frac: float = 0.5, min_dwell: int = 10, *,
                        onset_window: int = OPEN_ONSET_WINDOW) -> List[Tuple[int, str]]:
    """v11.1b robust gripper events (kf_event_rule v11_1): [(onset step, 'grasp' | 'release')] = pair_filter(
    gripper_events_v111_raw(width, delta, open_frac), min_dwell)."""
    _event_args(delta, open_frac, min_dwell, onset_window)
    raw = gripper_events_v111_raw(width, delta, open_frac, onset_window=onset_window)
    return pair_filter([(e['step'], e['kind']) for e in raw], min_dwell)


def gripper_event_steps(width, delta: float = 0.01, *, rule: str = 'v11_0', open_frac: float = 0.5,
                        min_dwell: int = 10) -> List[Tuple[int, str]]:
    """Full-rate gripper opening width (T,) of the SOURCE demo -> [(onset step, 'grasp' | 'release')].
    rule 'v11_0' (this function's default; the v11.0 / v11.1 events): a thin wrapper of
    ksp.eval.oracle_events.gripper_events_from_width (zig-zag hysteresis close_delta = open_delta = delta, onset
    back-tracking, no open event before the first close); open_frac / min_dwell unused. rule 'v11_1' (the v11.1b
    config default kf_event_rule): gripper_events_v111(width, delta, open_frac, min_dwell)."""
    if rule == 'v11_0':
        evs = OE.gripper_events_from_width(np.asarray(width, np.float64).reshape(-1), close_delta=float(delta),
                                           open_delta=float(delta))
        return [(int(e['step']), EVENT_KIND[e['kind']]) for e in evs]
    if rule == 'v11_1':
        return gripper_events_v111(width, delta, open_frac, min_dwell)
    raise ValueError(f'gripper event rule must be one of {EVENT_RULES}, got {rule!r}')


def event_rule_stats(width, delta: float = 0.01, open_frac: float = 0.5, min_dwell: int = 10) -> Dict[str, list]:
    """The executor's offline comparison of the rules on one width trace: dict(v11_0 = the zig-zag events, v11_1 = the
    robust events, raw = the v11_1 detections before the pair filter), each [(onset step, kind)]."""
    raw = [(e['step'], e['kind']) for e in gripper_events_v111_raw(width, delta, open_frac)]
    return dict(v11_0=gripper_event_steps(width, delta, rule='v11_0'), v11_1=pair_filter(raw, min_dwell), raw=raw)


def event_rule_record(rule: str, delta: float, open_frac: float = 0.5, min_dwell: int = 10) -> np.ndarray:
    """(4,) float64 [EVENT_RULES index, delta, open_frac, min_dwell]: the rule a ksp11_kf block's events were detected
    with (the block field `event_rule`; check_event_rule compares it with an encoder's config)."""
    if rule not in EVENT_RULES:
        raise ValueError(f'gripper event rule must be one of {EVENT_RULES}, got {rule!r}')
    return np.asarray([EVENT_RULES.index(rule), float(delta), float(open_frac), float(min_dwell)], np.float64)


def check_event_rule(record, rule: str, delta: float, open_frac: float = 0.5, min_dwell: int = 10) -> None:
    """ValueError when a block's `event_rule` record (event_rule_record) is not the given rule: rule and delta always,
    open_frac / min_dwell for v11_1 only (the zig-zag rule has neither). One rule for training and evaluation. The
    tolerance survives a float32 copy of the record (1e-6 relative)."""
    r = np.asarray(record, np.float64).reshape(-1)
    want = event_rule_record(rule, delta, open_frac, min_dwell)
    if len(r) != len(want) or not np.isfinite(r).all() or not 0 <= int(round(r[0])) < len(EVENT_RULES):
        raise ValueError(f'ksp11_kf event_rule record {r.tolist()} is malformed (expected {want.tolist()})')
    got = EVENT_RULES[int(round(r[0]))]
    n = 4 if rule == 'v11_1' else 2
    if got != rule or not np.allclose(r[1:n], want[1:n], rtol=1e-6, atol=1e-9):
        raise ValueError(f'ksp11_kf block events were detected with rule {got} (delta {r[1]:g}, open_frac {r[2]:g}, '
                         f'min_dwell {r[3]:g}) but the encoder expects {rule} (delta {float(delta):g}, open_frac '
                         f'{float(open_frac):g}, min_dwell {int(min_dwell)}): build the block with the encoder\'s rule '
                         '(ksp11.config.event_config: training = the workspace data config, evaluation = '
                         'ksp11.eval.make_engine / attach_keyframes(events=...))')


def gripper_width(qpos) -> np.ndarray:
    """gripper_states (T, 2) finger positions -> opening width (oracle_events.gripper_width)."""
    return OE.gripper_width(qpos)


# ------------------------------------------------------------------------------------------------ candidates
def transit_runs(phase) -> List[Tuple[int, int]]:
    """Maximal runs (s, e) (inclusive) of transit chunks (phase == 1), in time order."""
    ph = np.asarray(phase, np.int64).reshape(-1)
    out, i, n = [], 0, len(ph)
    while i < n:
        if ph[i] == 1:
            s = i
            while i < n and ph[i] == 1:
                i += 1
            out.append((s, i - 1))
        else:
            i += 1
    return out


def _identity(c: dict):
    return ('native', int(c['step'])) if c['is_native'] else ('chunk', int(c['chunk']))


def candidates(n_chunks: int, chunk_n: int, phase, kk, rho, grip_events_src_steps, src_chunk_map, rng, kf_random: int
               ) -> List[dict]:
    """Candidate list of one prompt (spec §2.1, brief §2). phase / kk / rho (n,) of the prompt's Stage 0 segmentation;
    grip_events_src_steps [(source step, 'grasp' | 'release')]; src_chunk_map (n,) source chunk of every prompt chunk
    (ksp9_src_chunk; None = identity); rng: numpy Generator for the random controls (None only with kf_random 0).
    An event whose source chunk is absent from the augmented prompt is skipped (brief §2).        # FABLE-REVIEW
    Random controls avoid every chunk another candidate uses (its 1 Hz frame and its native event frame, which lies
    within one second of it); fewer free chunks than kf_random -> as many as there are.          # FABLE-REVIEW
    Returned in time order: (chunk, priority, native step)."""
    n = int(n_chunks)
    ph = np.asarray(phase, np.int64).reshape(-1)
    k = np.asarray(kk, np.int64).reshape(-1)
    r = np.asarray(rho, np.float64).reshape(-1)
    if not (len(ph) == len(k) == len(r) == n) or n < 1:
        raise ValueError(f'phase / k / rho must have the prompt length {n}')
    p = k.astype(np.float64) + r
    src = np.arange(n, dtype=np.int64) if src_chunk_map is None else np.asarray(src_chunk_map, np.int64).reshape(-1)
    if len(src) != n:
        raise ValueError(f'src_chunk_map has {len(src)} entries for {n} chunks')
    cands: List[dict] = []
    for e, (s, kind) in enumerate(grip_events_src_steps or []):
        if kind not in NATIVE_KINDS:
            raise ValueError(f'gripper event kind {kind!r}')
        hit = np.flatnonzero(src == int(s) // int(chunk_n))
        if not len(hit):
            continue
        i = int(hit[0])
        cands.append(dict(kind=kind, step=int(s), chunk=i, p=float(p[i]), transit=None, is_native=True, event=e))
    for t, (s, e) in enumerate(transit_runs(ph)):
        cands.append(dict(kind='transit_start', step=None, chunk=int(s), p=float(k[s] + r[s]), transit=t,
                          is_native=False, event=None))
        end = e + 1 if e + 1 < n else e
        cands.append(dict(kind='transit_end', step=None, chunk=int(end), p=float(k[e] + 1), transit=t,
                          is_native=False, event=None))
    cands.append(dict(kind='first', step=None, chunk=0, p=float(p[0]), transit=None, is_native=False, event=None))
    cands.append(dict(kind='last', step=None, chunk=n - 1, p=float(p[n - 1]), transit=None, is_native=False,
                      event=None))
    best: Dict[tuple, dict] = {}
    for c in cands:                                    # dedup by frame identity, the higher priority (lower rank) wins
        key = _identity(c)
        if key not in best or PRIORITY[c['kind']] < PRIORITY[best[key]['kind']]:
            best[key] = c
    kept = list(best.values())
    m = int(kf_random)
    if m > 0:
        used = {int(c['chunk']) for c in kept}
        free = np.asarray([i for i in range(n) if i not in used], np.int64)
        if len(free):
            if rng is None:
                raise ValueError('random control candidates need an rng (dataset rng / sha256(prompt uid))')
            pick = np.sort(rng.choice(free, size=min(m, len(free)), replace=False))
            for i in pick:
                kept.append(dict(kind='random', step=None, chunk=int(i), p=float(p[int(i)]), transit=None,
                                 is_native=False, event=None))
    kept.sort(key=lambda c: (int(c['chunk']), PRIORITY[c['kind']], -1 if c['step'] is None else int(c['step'])))
    return kept


def kinds_array(cands: Sequence[dict]) -> np.ndarray:
    return np.asarray([type_index(c['kind']) for c in cands], np.int64)


def count_kinds(cands: Sequence[dict]) -> Dict[str, int]:
    out = {k: 0 for k in KINDS[:-1]}
    for c in cands:
        out[c['kind']] += 1
    return out


# ------------------------------------------------------------------------------------------------ footprints
def patch_change_norms(Wp) -> np.ndarray:
    """(n, P, c) patch features of the world branch -> (n - 1, P) |Ep_{i+1} - Ep_i| per patch (numpy)."""
    X = np.asarray(Wp, np.float64)
    if len(X) < 2:
        return np.zeros((0, X.shape[1]))
    return np.linalg.norm(X[1:] - X[:-1], axis=-1)


FOOTPRINT_MODES = ('v11_1c', 'v11_1b', 'v11_1', 'v11_0')   # footprint_rule: v11_1c (default, D3'') | v11_1b | v11_1 | v11_0
TAU_HOLD = 2.0                          # v11.1b footprint_tau_hold (chunks): decay of the hold-based native footprints
HOLD_LOOKBACK = 3                       # chunks: a release without an open hold starts its hold at max(c_r - 3, 0)
DST_KINDS = ('release', 'transit_end')            # v11.1b: candidates whose correspondence is the DESTINATION
ORIGIN_KINDS = ('grasp', 'transit_start')         # ... and those of the origin (unchanged semantics)
CORR_DST_FRAMES = ('run_start', 'event')          # v11.1b corr_dst_frame


def hold_pairs(cands: Sequence[dict], n: int) -> List[dict]:
    """Gripper holds of a prompt (v11.1b, Fable's amendment 2026-10-19): the native candidates walked in time order
    (prompt chunk, then source step); a `grasp` opens a hold (c_g = its chunk), the next `release` closes it (c_r = its
    chunk); a grasp still open at the end closes at c_r = n - 1; a release without an open hold gets c_g =
    max(c_r - HOLD_LOOKBACK, 0) and grasp None. A grasp while a hold is open (the release between them is absent from
    the augmented prompt) closes the open hold at c_r = max(c_g, its chunk - 1) with release None.       # FABLE-REVIEW
    -> [dict(grasp=candidate index | None, release=candidate index | None, c_g, c_r)] in time order; every native
    candidate is in exactly one hold."""
    nat = sorted((j for j, c in enumerate(cands) if c['is_native']),
                 key=lambda j: (int(cands[j]['chunk']), -1 if cands[j]['step'] is None else int(cands[j]['step'])))
    holds: List[dict] = []
    cur = None
    for j in nat:
        c = cands[j]
        ch = int(c['chunk'])
        if c['kind'] == 'grasp':
            if cur is not None:
                cur['c_r'] = max(cur['c_g'], ch - 1)
                holds.append(cur)
            cur = dict(grasp=int(j), release=None, c_g=ch, c_r=None)
        elif c['kind'] == 'release':
            if cur is not None:
                cur.update(release=int(j), c_r=ch)
                holds.append(cur)
                cur = None
            else:
                holds.append(dict(grasp=None, release=int(j), c_g=max(ch - HOLD_LOOKBACK, 0), c_r=ch))
        else:
            raise ValueError(f'native candidate of kind {c["kind"]!r}')
    if cur is not None:
        cur['c_r'] = max(cur['c_g'], int(n) - 1)
        holds.append(cur)
    return holds


def _cand_index(c, cands: Sequence[dict]) -> int:
    """Index of candidate c (a dict of cands, or an index) in cands."""
    if isinstance(c, (int, np.integer)):
        return int(c)
    for j, x in enumerate(cands):
        if x is c:
            return j
    for j, x in enumerate(cands):
        if x == c:
            return j
    raise ValueError(f'candidate {c} is not in the candidate list')


def corr_key_chunk(c, cands: Sequence[dict], runs: Sequence[Tuple[int, int]], mode: str = 'run_start', *,
                   holds: Optional[List[dict]] = None, footprint_rule: str = 'v11_1c') -> Optional[int]:
    """v11.1b corr_dst_frame: the PROMPT chunk whose 1 Hz (world) frame is the correspondence key frame of candidate c
    (a dict of cands or its index), or None = the candidate's own frame as before (native: its event frame; others:
    their chunk's frame). mode 'event' -> None for every candidate (v11.1). mode 'run_start' (Fable's amendment): a
    release -> c_g of its hold (hold_pairs; the grasp chunk's frame: the object still at its origin, the destination
    as it looks before the object arrives = what the policy sees while carrying; no paired grasp -> max(c_r - 3, 0));
    transit_end -> its run's start s; every other kind -> None. The footprints are not affected. holds: hold_pairs of
    cands (computed when None; c_g does not depend on the prompt length)."""
    if mode not in CORR_DST_FRAMES:
        raise ValueError(f'corr_dst_frame must be one of {CORR_DST_FRAMES}, got {mode!r}')
    j = _cand_index(c, cands)
    c = cands[j]
    if mode == 'event' or c['kind'] not in DST_KINDS:
        return None
    if c['kind'] == 'transit_end':
        t = c.get('transit')
        if t is None or not 0 <= int(t) < len(runs):
            return None
        return int(runs[int(t)][0])
    if holds is None:
        holds = hold_pairs(cands, 1 + max(int(x['chunk']) for x in cands))
    for h in holds:
        if h['release'] == j:
            if footprint_rule == 'v11_1c':            # the run inside the hold (the one the footprint uses): its start
                t = run_in_hold('release', h, runs)   # (as transit_end does; D3''); none -> the hold's grasp chunk
                if t is not None:
                    return int(runs[int(t)][0])
            return int(h['c_g'])
    return None


def corr_key_chunks(cands: Sequence[dict], sel, phase, mode: str = 'run_start', *,
                    footprint_rule: str = 'v11_1c') -> np.ndarray:
    """(len(sel),) int64 corr_key_chunk of the selected candidates (corr_order), -1 = None (own frame)."""
    runs = transit_runs(phase)
    holds = hold_pairs(cands, len(np.asarray(phase).reshape(-1)))
    out = [corr_key_chunk(int(j), cands, runs, mode, holds=holds, footprint_rule=footprint_rule)
           for j in np.asarray(sel, np.int64).reshape(-1)]
    return np.asarray([-1 if x is None else int(x) for x in out], np.int64)


def _hold_change(D: np.ndarray, kind: str, c_g: int, c_r: int, tau: float) -> Optional[np.ndarray]:
    """v11.1b native footprint (unnormalised): the hold's own change rows D_i (i in 0..n-2), grasp: i = max(c_g - 1, 0)
    .. min(c_r, n - 2) weighted exp(-max(i - c_g, 0) / tau); release: i = c_g .. min(c_r, n - 2) weighted
    exp(-max(c_r - 1 - i, 0) / tau). None when the hold has no change row."""
    last = len(D) - 1
    if kind == 'grasp':
        lo, hi = max(int(c_g) - 1, 0), min(int(c_r), last)
    else:
        lo, hi = int(c_g), min(int(c_r), last)
    if hi < lo:
        return None
    i = np.arange(lo, hi + 1)
    lag = np.maximum(i - int(c_g), 0) if kind == 'grasp' else np.maximum(int(c_r) - 1 - i, 0)
    return (np.exp(-lag / float(tau))[:, None] * D[i]).sum(0)


def footprint_source(c: dict, runs: Sequence[Tuple[int, int]]) -> Optional[Tuple[int, str]]:
    """(run index, 'early' | 'late') whose change footprint candidate c takes (spec §2.9), None = uniform.
    transit_start / transit_end -> their own run (early / late). grasp -> F_early of the FIRST run whose start chunk
    s >= the grasp's prompt chunk (none: the last run); release -> F_late of the LAST run whose end chunk e <= the release's
    prompt chunk (none: the first run). The event's prompt chunk is the candidate's `chunk` (= the first prompt chunk showing
    the event's source chunk, keyframes.candidates), i.e. runs and events are compared in the prompt's own chunk index
    (the Stage 0 runs are segmented on the augmented prompt).                                       # FABLE-REVIEW"""
    kind = c['kind']
    if kind in ('transit_start', 'transit_end'):
        return int(c['transit']), ('early' if kind == 'transit_start' else 'late')
    if not runs or kind not in NATIVE_KINDS:
        return None
    ch = int(c['chunk'])
    if kind == 'grasp':
        after = [t for t, (s, _) in enumerate(runs) if s >= ch]
        return (after[0] if after else len(runs) - 1), 'early'
    before = [t for t, (_, e) in enumerate(runs) if e <= ch]
    return (before[-1] if before else 0), 'late'


def run_in_hold(key: str, hold: dict, runs: Sequence[Tuple[int, int]]) -> Optional[int]:
    """v11_1c (Fable 2026-10-19 on D3'' addendum 3): the transit run a gripper event's footprint comes from, constrained
    to the event's own hold [c_g, c_r] (a carried object moves only while held): grasp -> the FIRST run whose start s lies
    in [c_g, c_r - 1] (the carry leaving the origin), release -> the LAST run whose end e lies in [c_g + 1, c_r] (the carry
    arriving). The open ends exclude a run that starts AT the release chunk or ends AT the grasp chunk (a knob turn whose
    release coincides with the next sub-task's run start, D3' trial 4). None when no run starts / ends inside the hold (a
    knob turn, a push: the hold's own change rows are used instead).
    The sharp F_early / F_late rows of that run replace v11_1b's hold-smeared sum: D3'' showed the smeared release footprint
    lost the destination (p_hit 0.28 -> 0.06) while transit_end's F_late at the run start found it (0.39 -> 0.67)."""
    c_g, c_r = int(hold['c_g']), int(hold['c_r'])
    if key == 'grasp':                                # the carry starts strictly before the release chunk
        inside = [t for t, (s, _) in enumerate(runs) if c_g <= s <= c_r - 1]
        return inside[0] if inside else None
    inside = [t for t, (_, e) in enumerate(runs) if c_g + 1 <= e <= c_r]   # and ends strictly after the grasp chunk
    return inside[-1] if inside else None


def footprints(Wp_change, cands: Sequence[dict], phase, floor_rel: float = 0.1, n_patches: int = 196, *,
               mode: str = 'v11_1c', tau_hold: float = TAU_HOLD) -> np.ndarray:
    """(C, P) float32 world-change footprints, sum-normalised (rows sum to 1). Wp_change (n - 1, P) = row i is
    |Ep_{i+1} - Ep_i| per patch (patch_change_norms), or None (no world patches: all uniform).
    mode 'v11_1c' (the default; Fable on D3'' addendum 3): as 'v11_1b' but a grasp / release whose hold contains a transit
    run start / end (run_in_hold) takes that run's sharp F_early / F_late instead of the hold-smeared sum; the smeared sum
    stays the fallback (knob turns, pushes: no run inside the hold).
    mode 'v11_1b' (Fable's amendment 2026-10-19, D3' trials 4 / 5: HSMM runs and gripper events do not
    always pair up, so the run-nearest rule can hand an event ANOTHER sub-task's run): transit_start / transit_end as
    'v11_1' (F_early / F_late of their own run); grasp / release from their hold's own change rows (hold_pairs,
    _hold_change with tau_hold: early changes go to the grasp, late ones to the release); first / last / random,
    a footprint without any change (or without rows) -> uniform 1 / P.
    mode 'v11_1' (spec §2.9): F_early(run s..e) = D_{s-1} + D_s, F_late = D_{e-1} + D_e (rows outside 0..n-2 dropped;
    after the sum-normalisation this equals clamping the index), assigned by footprint_source (grasp / release too);
    NO floor (floor_rel is ignored in both v11.1 modes); a candidate without a source run, or whose source footprint
    has no change -> uniform 1 / P.
    mode 'v11_0' (corr: learned = v11.0 exactly): the v11.0 rule (_footprints_v110).
    The function's default mode follows the config default footprint_rule (v11_1c); the encoder always passes its
    footprint_rule explicitly.                                                                       # FABLE-REVIEW"""
    if mode == 'v11_0':
        return _footprints_v110(Wp_change, cands, phase, floor_rel, n_patches)
    if mode not in ('v11_1c', 'v11_1b', 'v11_1'):
        raise ValueError(f'footprint mode must be one of {FOOTPRINT_MODES}, got {mode!r}')
    tau = float(tau_hold)
    hold_based = mode in ('v11_1c', 'v11_1b')
    if hold_based and not (math.isfinite(tau) and tau > 0):
        raise ValueError(f'footprint tau_hold must be a finite number > 0 (chunks), got {tau_hold!r}')
    P = int(n_patches) if Wp_change is None else int(np.asarray(Wp_change).shape[1])
    C = len(cands)
    F = np.full((C, P), 1.0 / P)
    if Wp_change is None or C == 0:
        return F.astype(np.float32)
    D = np.asarray(Wp_change, np.float64)
    n1 = len(D)
    runs = transit_runs(phase)
    if n1 == 0:
        return F.astype(np.float32)

    def change(a: int, b: int):
        rows = [i for i in (a, b) if 0 <= i < n1]
        return D[rows].sum(0) if rows else None
    parts = dict(early=[change(s - 1, s) for s, _ in runs], late=[change(e - 1, e) for _, e in runs])
    hold_of: Dict[int, Tuple[str, dict]] = {}
    if hold_based:
        for h in hold_pairs(cands, len(np.asarray(phase).reshape(-1))):
            for key in ('grasp', 'release'):
                if h[key] is not None:
                    hold_of[int(h[key])] = (key, h)
    for j, c in enumerate(cands):
        if hold_based and c['is_native']:
            key, h = hold_of[j]
            t = run_in_hold(key, h, runs) if mode == 'v11_1c' else None
            if t is not None:                         # v11_1c: the sharp rows of the run inside the hold
                m = parts['early' if key == 'grasp' else 'late'][t]
            else:                                     # v11_1b, or v11_1c without a run inside the hold
                m = _hold_change(D, key, h['c_g'], h['c_r'], tau)
        else:
            src = footprint_source(c, runs)
            m = None if src is None else parts[src[1]][src[0]]
        if m is None:
            continue
        tot = float(m.sum())
        if not tot > 0:
            continue
        F[j] = m / tot
    return F.astype(np.float32)


def footprint_hat(F) -> np.ndarray:
    """(C, P) sum-normalised footprints -> max-normalised F^ in [0, 1] (the omega logits use alpha F^: a sum-normalised
    footprint is ~1 / P per patch). A uniform row -> 1 everywhere; an all-zero row (cannot come out of footprints) -> 0."""
    F = np.asarray(F, np.float64)
    top = F.max(axis=-1, keepdims=True) if F.size else np.ones(F.shape[:-1] + (1,))
    return (F / np.maximum(top, 1e-12)).astype(np.float32)


def upsample_footprint(F, grid_from: int = GRID_FULL, grid_to: int = 28) -> np.ndarray:
    """(C, grid_from^2) -> (C, grid_to^2): nearest-neighbour upsampling (each patch -> its (grid_to / grid_from)^2 block,
    row-major grids) re-normalised to sum 1 per row (spec §2.9: the 14 x 14 world footprint on the 28 x 28 grid of the
    448-px explicit path; F^ is unchanged by it)."""
    F = np.asarray(F, np.float64)
    gf, gt = int(grid_from), int(grid_to)
    if gt % gf:
        raise ValueError(f'grid_to {gt} must be a multiple of grid_from {gf}')
    C = F.shape[0]
    if F.shape[1] != gf * gf:
        raise ValueError(f'footprints have {F.shape[1]} patches, expected {gf} x {gf}')
    k = gt // gf
    up = np.repeat(np.repeat(F.reshape(C, gf, gf), k, axis=1), k, axis=2).reshape(C, gt * gt)
    tot = up.sum(1, keepdims=True)
    up = np.where(tot > 0, up / np.maximum(tot, 1e-300), 1.0 / (gt * gt))
    return up.astype(np.float32)


def _footprints_v110(Wp_change, cands: Sequence[dict], phase, floor_rel: float = 0.1,
                     n_patches: int = 196) -> np.ndarray:
    """The v11.0 rule (spec §1.2 / §2.7b, kept for corr: learned): a transit candidate (start or end of run s..e) gets
    m_p = sum_{i = s-1..e} |Ep_{i+1} - Ep_i|_p (the changes whose both frames lie in [s - 1, e + 1], i.e. the last
    plateau frame before the transit to the first frame after it), floored at floor_rel x max_p m_p, normalised to sum
    1; every other candidate - and a transit without any change - uniform 1 / P. Wp_change (n - 1, P) or None (no world
    patches: all uniform)."""
    P = int(n_patches) if Wp_change is None else int(np.asarray(Wp_change).shape[1])
    C = len(cands)
    F = np.full((C, P), 1.0 / P)
    if Wp_change is None or C == 0:
        return F.astype(np.float32)
    D = np.asarray(Wp_change, np.float64)
    runs = transit_runs(phase)
    n1 = len(D)
    for j, c in enumerate(cands):
        if c['kind'] not in ('transit_start', 'transit_end') or n1 == 0:
            continue
        s, e = runs[int(c['transit'])]
        lo, hi = max(s - 1, 0), min(e, n1 - 1)
        if hi < lo:
            continue
        m = D[lo:hi + 1].sum(0)
        top = float(m.max())
        if not top > 0:
            continue
        m = np.maximum(m, float(floor_rel) * top)
        F[j] = m / m.sum()
    return F.astype(np.float32)


def pool_footprints(F, grid_full: int = GRID_FULL, grid_pool: int = GRID_POOL) -> np.ndarray:
    """(C, grid_full^2) -> (C, grid_pool^2) by summing the s x s blocks (s = grid_full / grid_pool): a sum-normalised
    footprint stays sum-normalised (uniform 1 / 196 -> uniform 1 / 49)."""
    F = np.asarray(F, np.float64)
    s = int(grid_full) // int(grid_pool)
    if s * int(grid_pool) != int(grid_full):
        raise ValueError('grid_pool must divide grid_full')
    C = F.shape[0]
    g = F.reshape(C, int(grid_pool), s, int(grid_pool), s).sum((2, 4))
    return g.reshape(C, -1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ budget
def budget(n_tokens_per_frame_list, patch_budget: int, grid_full: int = GRID_FULL, grid_pool: int = GRID_POOL) -> bool:
    """Pool every key frame of the prompt to grid_pool x grid_pool iff the total full-resolution key-frame token count
    (agentview + wrist frames; a list of per-frame counts, or an int number of frames at grid_full^2) exceeds
    patch_budget (spec §2.6; all-or-nothing per prompt, so shapes are uniform within a prompt)."""
    if isinstance(n_tokens_per_frame_list, (int, np.integer)):
        total = int(n_tokens_per_frame_list) * int(grid_full) ** 2
    else:
        total = int(sum(int(x) for x in n_tokens_per_frame_list))
    return bool(total > int(patch_budget))


def tokens_after_budget(n_frames: int, pool: bool, grid_full: int = GRID_FULL, grid_pool: int = GRID_POOL) -> int:
    return int(n_frames) * (int(grid_pool) ** 2 if pool else int(grid_full) ** 2)


# ------------------------------------------------------------------------------------------------ geometry
def patch_centres(grid: int) -> np.ndarray:
    """(grid^2, 2) patch centres in [0, 1]^2, (x = column, y = row), row-major (= ksp9.events.patch_coords)."""
    r, c = np.meshgrid(np.arange(grid), np.arange(grid), indexing='ij')
    return np.stack([(c.reshape(-1) + 0.5) / grid, (r.reshape(-1) + 0.5) / grid], axis=1)


def sinusoidal_2d_np(grid: int, dim: int, ref_grid: int = GRID_FULL, temperature: float = 10000.0) -> np.ndarray:
    """(grid^2, dim) fixed 2-D sine-cosine embedding (MAE / ViT convention: half the channels encode y, half x;
    [sin, cos] of position x omega_k, omega_k = 1 / temperature^(k / (dim / 4))). The position is the patch centre in
    units of the REFERENCE grid (centre x ref_grid - 0.5): the pooled 7 x 7 grid gets the embedding of the physical
    centres of its 2 x 2 blocks, so pooled and full key frames share one coordinate frame.          # FABLE-REVIEW"""
    if dim % 4:
        raise ValueError('sinusoidal_2d needs dim divisible by 4')
    xy = patch_centres(int(grid)) * float(ref_grid) - 0.5                 # (G, 2): full grid -> 0..13
    q = dim // 4
    omega = 1.0 / float(temperature) ** (np.arange(q, dtype=np.float64) / q)

    def enc(v):
        a = v[:, None] * omega[None]
        return np.concatenate([np.sin(a), np.cos(a)], 1)
    return np.concatenate([enc(xy[:, 1]), enc(xy[:, 0])], 1).astype(np.float32)        # [y-half ; x-half]


def frac(p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    return p - np.floor(p)


# ------------------------------------------------------------------------------------------------ explicit slots
def select_explicit_np(kinds, kappa, g, r, eps: float = 1e-8):
    """Numpy twin of matcher.select_explicit (spec §2.4): per row b, for each kind in EXPLICIT_KINDS the candidate with
    the largest kappa * g (absent kind -> zero slot, valid False), plus one `random` slot = the kappa-weighted mean of the
    random candidates' readouts. kinds (C,), kappa (B, C), g (C,), r (B, C, D) -> (slots (B, 5, D), valid (B, 5),
    chosen (B, 4) candidate index or -1)."""
    kinds = np.asarray(kinds, np.int64).reshape(-1)
    kappa = np.asarray(kappa, np.float64)
    g = np.asarray(g, np.float64).reshape(-1)
    r = np.asarray(r, np.float64)
    B, C = kappa.shape
    D = r.shape[-1]
    slots = np.zeros((B, len(EXPLICIT_KINDS) + 1, D))
    valid = np.zeros((B, len(EXPLICIT_KINDS) + 1), bool)
    chosen = np.full((B, len(EXPLICIT_KINDS)), -1, np.int64)
    score = kappa * g[None]
    for j, name in enumerate(EXPLICIT_KINDS):
        idx = np.flatnonzero(kinds == type_index(name))
        if not len(idx):
            continue
        best = idx[np.argmax(score[:, idx], axis=1)]
        chosen[:, j] = best
        slots[:, j] = r[np.arange(B), best]
        valid[:, j] = True
    idx = np.flatnonzero(kinds == type_index('random'))
    if len(idx):
        w = kappa[:, idx]
        slots[:, -1] = (w[..., None] * r[:, idx]).sum(1) / (w.sum(1, keepdims=True) + eps)
        valid[:, -1] = True
    return slots, valid, chosen


# ------------------------------------------------------------------------------------------------ v11.1 correspondence
# The explicit path's candidates (spec §2.9): the four explicit kinds (one slot each) + the random controls (the random
# summary slot, kappa-weighted). first / last never reach a slot, so they get no correspondence.     # FABLE-REVIEW
# ------------------------------------------------------------------------------------------------ v12 (brief M6)
GATE_TARGET_RADIUS = 0.5               # v12 Part B (Fable 2026-10-25): y = 1 iff |p_c - p_t| <= 0.5 in world coordinates (k + rho):
                                       # the grasp of a carry (p ~ k) is active in its first half, the release (p ~ k + 1) in its
                                       # second half; radius 1 would mark the neighbouring sub-task's key states active too
SERVO_PER_KIND = 5                     # v12 Part D phi per explicit kind: [dx, dy, |d|, kappa, valid]
SERVO_PHI_DIM = len(EXPLICIT_KINDS) * SERVO_PER_KIND + 2          # + frac(p_t) + e_valid = 22


def _softmax_np(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def select_explicit_soft_np(kinds, kappa, g, r, tau: float, eps: float = 1e-8):
    """Numpy twin of matcher.select_explicit_soft (v12 Part B): per explicit kind the weights w = softmax over the kind's
    candidates of kappa g / tau and the slot sum_c w_c g_c r_c (the g factor puts g on R's graph); chosen = the argmax
    (as select_explicit_np); the random summary slot unchanged. -> (slots (B, 5, D), valid (B, 5), chosen (B, 4),
    weights (B, 4, C): w on the kind's candidates, 0 elsewhere and for an absent kind). tau -> 0: slot -> g_best r_best
    (= the v11 slot scaled by its g) and weights -> one-hot(chosen) (exact ties excepted)."""
    kinds = np.asarray(kinds, np.int64).reshape(-1)
    kappa = np.asarray(kappa, np.float64)
    g = np.asarray(g, np.float64).reshape(-1)
    r = np.asarray(r, np.float64)
    slots, valid, chosen = select_explicit_np(kinds, kappa, g, r, eps)
    B, C = kappa.shape
    W = np.zeros((B, len(EXPLICIT_KINDS), C))
    score = kappa * g[None]
    for j, name in enumerate(EXPLICIT_KINDS):
        idx = np.flatnonzero(kinds == type_index(name))
        if not len(idx):
            continue
        w = _softmax_np(score[:, idx] / float(tau), axis=1)                    # (B, n_k)
        W[:, j, idx] = w
        slots[:, j] = ((w * g[idx][None])[..., None] * r[:, idx]).sum(1)
    return slots, valid, chosen, W


def selection_weights_np(chosen, C: int) -> np.ndarray:
    """One-hot selection weights (B, 4, C) of the v11 argmax rule (chosen (B, 4), -1 = absent kind -> a zero row)."""
    ch = np.asarray(chosen, np.int64)
    B = ch.shape[0]
    W = np.zeros((B, ch.shape[1], int(C)))
    b, k = np.nonzero(ch >= 0)
    W[b, k, ch[b, k]] = 1.0
    return W


def gate_targets_np(kinds, p_c, p_t, radius: float = GATE_TARGET_RADIUS):
    """v12 Part B gate target (no labels): kinds (C,), p_c (C,) the candidates' world coordinates (k + rho, the RoPE
    coordinate), p_t (B,) the world layer's progress of the current rows (loc['p_t_used'], same coordinates) ->
    (y (B, C) float, 1 iff |p_c - p_t| <= radius, explicit (C,) bool = the candidates of EXPLICIT_KINDS, the only ones
    the loss averages over).                                                                        # FABLE-REVIEW"""
    kinds = np.asarray(kinds, np.int64).reshape(-1)
    pc = np.asarray(p_c, np.float64).reshape(-1)
    pt = np.asarray(p_t, np.float64).reshape(-1)
    y = (np.abs(pc[None, :] - pt[:, None]) <= float(radius)).astype(np.float64)
    explicit = np.isin(kinds, [type_index(k) for k in EXPLICIT_KINDS])
    return y, explicit


def gate_loss_np(g, kinds, p_c, p_t, radius: float = GATE_TARGET_RADIUS, eps: float = 1e-12):
    """Numpy twin of the encoder's L_gate: mean over the explicit candidates x the current rows of BCE(g_c, y_bc) (g per
    prompt (C,), broadcast over the rows) -> (l_gate, g_active_mean (mean g over the y = 1 entries, None if none),
    g_inactive_mean); (0.0, None, None) without any explicit candidate."""
    y, ex = gate_targets_np(kinds, p_c, p_t, radius)
    if not ex.any():
        return 0.0, None, None
    gg = np.broadcast_to(np.asarray(g, np.float64).reshape(-1)[ex][None], y[:, ex].shape)
    yy = y[:, ex]
    gc = np.clip(gg, eps, 1.0 - eps)
    bce = -(yy * np.log(gc) + (1.0 - yy) * np.log(1.0 - gc))
    act = float(gg[yy > 0].mean()) if (yy > 0).any() else None
    ina = float(gg[yy == 0].mean()) if (yy == 0).any() else None
    return float(bce.mean()), act, ina


def servo_features_np(sel_w, kappa, m_soft, e=None, e_valid=None, p_t=None) -> np.ndarray:
    """Numpy twin of matcher.servo_features (v12 Part D): sel_w (B, 4, C_e) selection weights of the agentview explicit
    candidates (soft under gate_mode v12, one-hot argmax under v11), kappa (B, C_e), m_soft (B, C_e, 2), e (B, 2) the end
    effector in the same corr coordinates (None: no e), e_valid (B,) or None (= finite e), p_t (B,) or None ->
    phi (B, 22) = per kind k [m_k - e (2); |m_k - e|; kappa_k; valid_k] with m_k = sum_c w_kc m_c, kappa_k = sum_c w_kc
    kappa_c, valid_k = (the kind has a candidate) & e valid (an invalid kind: all 5 zeros), then [frac(p_t); e_valid]."""
    W = np.asarray(sel_w, np.float64)
    B = W.shape[0]
    K = W.shape[1]
    phi = np.zeros((B, SERVO_PHI_DIM))
    if e is None:
        ok = np.zeros(B, bool)
        e = np.zeros((B, 2))
    else:
        e = np.asarray(e, np.float64).reshape(B, 2)
        ok = np.isfinite(e).all(-1) & (np.ones(B, bool) if e_valid is None else np.asarray(e_valid, bool).reshape(B))
        e = np.where(ok[:, None], e, 0.0)
    if W.shape[-1]:
        kap = np.asarray(kappa, np.float64)
        m = np.asarray(m_soft, np.float64)
        mk = np.einsum('bkc,bcd->bkd', W, m)                                   # (B, 4, 2)
        kk = np.einsum('bkc,bc->bk', W, kap)                                   # (B, 4)
        present = W.sum(-1) > 0
        v = present & ok[:, None]
        d = (mk - e[:, None]) * v[..., None]
        blk = np.concatenate([d, np.linalg.norm(d, axis=-1, keepdims=True), (kk * v)[..., None],
                              v[..., None].astype(np.float64)], -1)            # (B, 4, 5)
        phi[:, :K * SERVO_PER_KIND] = blk.reshape(B, -1)
    if p_t is not None:
        phi[:, -2] = frac(np.asarray(p_t, np.float64).reshape(B))
    phi[:, -1] = ok.astype(np.float64)
    return phi


def servo_coef_np(alphas_cumprod, t) -> np.ndarray:
    """v12 Part D epsilon coefficient sqrt(abar_t) / sqrt(1 - abar_t): with eps' = eps - coef(t) s the implied
    x0 = (x_t - sqrt(1 - abar) eps') / sqrt(abar) moves by exactly +s."""
    a = np.asarray(alphas_cumprod, np.float64)[np.asarray(t, np.int64)]
    return np.sqrt(a) / np.sqrt(1.0 - a)


# ------------------------------------------------------------------------------------------------ v13 (brief M7)
NEXT_TOL = 0.25                        # kf_select next: a candidate is still "ahead" while p_c >= p_t - 0.25 (world
                                       # coordinates k + rho: the key state the robot is at / just passed stays selected)
SERVO13_PHI_DIM = 6                    # v13 Part D phi = [u_x, u_y, |d|, kappa, valid, grip_closed]
SERVO13_HIDDEN = 32                    # the v13 servo head's hidden width (brief M7)
SERVO_UNIT_EPS = 1e-2                  # u = d / sqrt(|d|^2 + eps^2) in the normalised corr coordinates (1/7 of a 14-grid
                                       # patch): |u| -> 1 away from the target, -> 0 on it, and |du/dd| <= 1 / eps (the
                                       # literal d / |d| has an unbounded gradient into m_soft at d = 0)    # FABLE-REVIEW
SERVO_GRIP_THR = 0.06                  # = the encoder key servo_grip_thr's default (m of RAW gripper width)
SERVO_OPEN_KINDS = ('grasp', 'transit_start')       # gripper open -> the next grasp, else the next transit_start
SERVO_CLOSED_KINDS = ('release', 'transit_end')     # gripper closed -> the next release, else the next transit_end


def select_next_np(kinds, p_c, p_t, kappa, tol: float = NEXT_TOL) -> np.ndarray:
    """v13 Part B kf_select next (numpy twin of matcher.next_choice): per row b and explicit kind, among the kind's
    candidates with p_c >= p_t[b] - tol the one with the smallest p_c (several with that p_c, e.g. the same chunk -> the
    largest kappa); none ahead -> the one with the largest p_c (the last of its kind; ties again by kappa); p_t None or a
    non-finite p_t[b] (no world layer) -> the largest kappa. Exact ties in kappa -> the first candidate. kinds (C,),
    p_c (C,) the candidates' world coordinates (k + rho), p_t (B,) or None, kappa (B, C) -> chosen (B, 4) int64 (-1 =
    the kind is absent). g plays no part."""
    kinds = np.asarray(kinds, np.int64).reshape(-1)
    pc = np.asarray(p_c, np.float64).reshape(-1)
    kap = np.asarray(kappa, np.float64)
    B = kap.shape[0]
    if len(pc) != len(kinds) or kap.shape[1] != len(kinds):
        raise ValueError(f'select_next: {len(kinds)} kinds, {len(pc)} p_c, kappa {kap.shape}')
    pt = np.full(B, np.nan) if p_t is None else np.asarray(p_t, np.float64).reshape(B)
    has = np.isfinite(pt)
    chosen = np.full((B, len(EXPLICIT_KINDS)), -1, np.int64)
    for j, name in enumerate(EXPLICIT_KINDS):
        idx = np.flatnonzero(kinds == type_index(name))
        if not len(idx):
            continue
        pk = pc[idx]
        for b in range(B):
            if has[b]:
                ahead = pk >= pt[b] - float(tol)
                tie = (ahead & (pk == pk[ahead].min())) if ahead.any() else (pk == pk.max())
            else:
                tie = np.ones(len(idx), bool)
            chosen[b, j] = idx[int(np.argmax(np.where(tie, kap[b, idx], -np.inf)))]
    return chosen


def select_explicit_next_np(kinds, kappa, p_c, p_t, r, eps: float = 1e-8, tol: float = NEXT_TOL):
    """Numpy twin of matcher.select_explicit_next (kf_select next): the explicit slot of each kind = r of its
    select_next_np candidate (one-hot), valid as select_explicit_np, the random summary slot unchanged -> (slots (B, 5,
    D), valid (B, 5), chosen (B, 4), weights (B, 4, C) one-hot)."""
    kinds = np.asarray(kinds, np.int64).reshape(-1)
    kappa = np.asarray(kappa, np.float64)
    r = np.asarray(r, np.float64)
    B, C = kappa.shape
    chosen = select_next_np(kinds, p_c, p_t, kappa, tol)
    slots, valid, _ = select_explicit_np(kinds, kappa, np.ones(C), r, eps)      # valid / the random slot (no g there)
    for j in range(len(EXPLICIT_KINDS)):
        ok = chosen[:, j] >= 0
        slots[ok, j] = r[np.flatnonzero(ok), chosen[ok, j]]
    return slots, valid, chosen, selection_weights_np(chosen, C)


def servo_active_np(chosen, closed) -> np.ndarray:
    """v13 Part D (numpy twin of matcher.servo_active): the candidate the servo acts on per row (index into the view's
    candidates, -1 = none) from the next-selection chosen (B, 4) and the phase closed (B,): open -> the next grasp, else
    the next transit_start; closed -> the next release, else the next transit_end."""
    ch = np.asarray(chosen, np.int64)
    cl = np.asarray(closed, bool).reshape(-1)
    col = {k: i for i, k in enumerate(EXPLICIT_KINDS)}

    def first(a, b):
        return np.where(ch[:, col[a]] >= 0, ch[:, col[a]], ch[:, col[b]])
    return np.where(cl, first(*SERVO_CLOSED_KINDS), first(*SERVO_OPEN_KINDS))


def servo_features_v13_np(active, kappa, m_soft, e=None, e_valid=None, closed=None) -> np.ndarray:
    """Numpy twin of matcher.servo_features_v13: active (B,) candidate index (-1 none), kappa (B, C_e), m_soft (B, C_e, 2),
    e (B, 2) / e_valid (B,) the end effector in the same corr coordinates (None: no e), closed (B,) or None (open) ->
    phi (B, 6) = [d / sqrt(|d|^2 + SERVO_UNIT_EPS^2) (2), sqrt(|d|^2 + 1e-12) (1), kappa_a (1), valid (1),
    grip_closed (1)], d = m_soft[b, a] - e[b]; valid = a >= 0 and e finite / valid; an invalid row has its first 5 entries
    0 (grip_closed kept)."""
    act = np.asarray(active, np.int64).reshape(-1)
    B = len(act)
    kap = np.asarray(kappa, np.float64).reshape(B, -1)
    m = np.asarray(m_soft, np.float64).reshape(B, -1, 2)
    cl = np.zeros(B) if closed is None else np.asarray(closed, bool).reshape(B).astype(np.float64)
    if e is None:
        ok = np.zeros(B, bool)
        e = np.zeros((B, 2))
    else:
        e = np.asarray(e, np.float64).reshape(B, 2)
        ok = np.isfinite(e).all(-1) & (np.ones(B, bool) if e_valid is None else np.asarray(e_valid, bool).reshape(B))
        e = np.where(ok[:, None], e, 0.0)
    v = (act >= 0) & ok
    phi = np.zeros((B, SERVO13_PHI_DIM))
    if m.shape[1]:
        rows, a0 = np.arange(B), np.maximum(act, 0)
        d = (m[rows, a0] - e) * v[:, None]
        n2 = (d * d).sum(-1)
        phi[:, :2] = d / np.sqrt(n2 + SERVO_UNIT_EPS ** 2)[:, None]
        phi[:, 2] = np.sqrt(n2 + 1e-12) * v
        phi[:, 3] = kap[rows, a0] * v
        phi[:, 4] = v
    phi[:, 5] = cl
    return phi


def grip_width_last_np(gripper_states) -> np.ndarray:
    """RAW gripper_states (B, T, 2) / (B, 2) = Panda finger qpos [x, -y] (robot0_gripper_qpos) -> the opening width
    q0 - q1 of the last obs step (B,) float64 (= gripper_width of that step)."""
    a = np.asarray(gripper_states, np.float64)
    if a.ndim == 3:
        a = a[:, -1]
    if a.ndim != 2 or a.shape[-1] != 2:
        raise ValueError(f'gripper_states must be (B, T, 2) or (B, 2), got {np.asarray(gripper_states).shape}')
    return a[:, 0] - a[:, 1]


def servo_input_shift_np(x, t, s, alphas_cumprod) -> np.ndarray:
    """Numpy twin of matcher.servo_input_shift (servo_apply input): x (B, T, A) the U-Net input x_t, t (B,) or one
    timestep, s (B, A) -> x - sqrt(abar_t) s (constant over the horizon): the forward-diffused residual a - s of the same
    noise when x_t = sqrt(abar_t) a + sqrt(1 - abar_t) eps."""
    x = np.asarray(x, np.float64)
    s = np.asarray(s, np.float64)
    a = np.asarray(alphas_cumprod, np.float64)[np.asarray(t, np.int64)]
    sq = np.broadcast_to(np.sqrt(a), (x.shape[0],))
    return x - sq[:, None, None] * s[:, None, :]


def servo_target_np(nactions) -> np.ndarray:
    """v13 L_servo target: BPP's normalised action block nactions (B, T, A) = normalizer['action'].normalize(
    batch['action']) (the trajectory the diffusion head models: horizon steps from the current one, end padding included,
    no observation steps) -> its mean over the horizon (B, A)."""
    return np.asarray(nactions, np.float64).mean(1)


def servo_loss_np(s, target, valid=None, dims=None) -> Tuple[float, Optional[float], Optional[float], Optional[float]]:
    """v13 L_servo (numpy twin of the encoder's): s (B, A) the servo head's output, target (B, A), valid (B,) the phi
    valid flags (None = every row) -> (l_servo = mean_b |s_b - t_b|^2 (every action dim, the gripper's included),
    l_servo_zero = mean_b |t_b|^2 (predicting 0), l_servo_const = mean_b |t_b - mean_b' t_b'|^2 (the best CONSTANT
    prediction on this batch: what the last layer's bias alone reaches, so only l_servo < l_servo_const says that phi
    is used), servo_gain = mean over the valid rows with |t_b| > 0 of |s_b| / |t_b|, None without any such row).
    v14 (brief M10) dims = the servo dims (a SERVO_DIMS name 'xy' | 'xyz' or a sequence of action indices): every term
    on those dims only and averaged over the VALID rows only (valid None = every row; the batch mean of l_servo_const is
    the valid rows' mean); no valid row -> (0.0, None, None, None) (the encoder keeps a zero loss in the graph). dims None
    = the v13 numbers exactly."""
    s = np.asarray(s, np.float64)
    t = np.asarray(target, np.float64)
    if dims is not None:
        idx = list(SERVO_DIMS[dims]) if isinstance(dims, str) else [int(d) for d in dims]
        sd, td = s[:, idx], t[:, idx]
        ok = np.ones(len(t), bool) if valid is None else np.asarray(valid, bool).reshape(-1)
        if not ok.any():
            return 0.0, None, None, None
        sd, td = sd[ok], td[ok]
        l = float(((sd - td) ** 2).sum(-1).mean())
        l0 = float((td ** 2).sum(-1).mean())
        lc = float(((td - td.mean(0, keepdims=True)) ** 2).sum(-1).mean())
        tn = np.linalg.norm(td, axis=-1)
        gain = float((np.linalg.norm(sd, axis=-1)[tn > 0] / tn[tn > 0]).mean()) if (tn > 0).any() else None
        return l, l0, lc, gain
    l = float(((s - t) ** 2).sum(-1).mean())
    l0 = float((t ** 2).sum(-1).mean())
    lc = float(((t - t.mean(0, keepdims=True)) ** 2).sum(-1).mean())
    tn = np.linalg.norm(t, axis=-1)
    ok = (tn > 0) & (np.ones(len(t), bool) if valid is None else np.asarray(valid, bool).reshape(-1))
    gain = float((np.linalg.norm(s, axis=-1)[ok] / tn[ok]).mean()) if ok.any() else None
    return l, l0, lc, gain


# ------------------------------------------------------------------------------------------------ v14 (brief M10)
SERVO14_PHI_DIM = 5                    # v14 phi = [min(dist, 0.6), clamp(dz, -0.6, 0.6), kappa_a, valid, grip_closed]
SERVO14_HIDDEN = 32                    # the v14 gain head's hidden width (= v13's)
SERVO14_DIST_CAP = 0.6                 # m: phi's distance entry is min(dist, 0.6)
SERVO14_DZ_CAP = 0.6                   # m: phi's height entry is clamp(dz, -0.6, 0.6)
SERVO14_MAX_DIST = 1.5                 # m: a target point farther than this (3-D) from the end effector is invalid
SERVO14_DET_EPS = 1e-9                 # |det| of the 2 x 2 back-projection system below it: singular (invalid)
SERVO14_FAR = 0.10                     # m: the train log's "far" rows (dist > 0.10) ...
SERVO14_NEAR = 0.05                    # ... and "near" rows (dist < 0.05)
SERVO_DIMS = dict(xy=(0, 1), xyz=(0, 1, 2))          # servo_dims -> the action indices the v14 shift may move
SERVO14_N_OUT = dict(xy=1, xyz=2)                    # the gain head's outputs: [g] | [g, s_z_raw]
BP_REASONS = ('ok', 'nan', 'singular', 'behind', 'far')   # backproject_np(with_reason=True) codes 0..4
# v14: SERVO_UNIT_EPS (above) is in METRES there - u = d_xy / sqrt(|d_xy|^2 + 0.01^2): |u| -> 1 beyond a few cm, -> 0 on
# the target, |du/dd| <= 100 / m                                                                       # FABLE-REVIEW
# v15 (brief M13): the where conditioning (where_cond on) and the delta direction (servo_dir delta)
WHERE_DIM = 10                         # f = [dX_r, dY_r, dx, dy, dz, |d_r|_xy, dist_xy, kappa_a, valid, closed]
WHERE_SCALE = 0.1                      # m: every length of f is divided by 0.1 m after the clamp ...
WHERE_CLAMP = 0.6                      # m: ... to +-0.6 m (the two norms to [0, 0.6]): metric entries in [-6, 6]
WHERE_BIG = 0.03                       # m: the train log's where_delta_big_frac = valid rows with |X - P_a|_xy > 3 cm
SERVO15_PHI_DIM = 6                    # servo_dir delta: the v14 phi (5) + min(|X - P_a|_xy, SERVO14_DIST_CAP)
SERVO15_DELTA_EPS = 1e-6               # m: |X - P_a|_xy below it -> u = 0 and the row is invalid for the SHIFT only


def norm_exact_np(v) -> np.ndarray:
    """v15: |v| over the last axis (the torch twin matcher._norm_exact: exact, 0 at 0 with a zero gradient there)."""
    return np.linalg.norm(np.asarray(v, np.float64), axis=-1)


def servo_delta_np(X_target, origin, valid):
    """v15 servo_dir delta (numpy twin of the origin branch of matcher.servo_features_v14): X_target (B, 3) the active key
    state's current point (the back-projection; NaN / 0 on invalid rows), origin (B, 3) its prompt point P_a, valid (B,)
    -> (delta (B, 2) = (X - P_a)_xy on the valid rows with a finite target and origin, 0 elsewhere; its norm (B,);
    nonzero (B,) bool = those rows with |delta|^2 >= SERVO15_DELTA_EPS^2 - the rows the shift may act on)."""
    X = np.asarray(X_target, np.float64).reshape(-1, 3)
    B = len(X)
    o = np.asarray(origin, np.float64).reshape(B, 3)
    v = np.asarray(valid, bool).reshape(B) & np.isfinite(X).all(-1) & np.isfinite(o).all(-1)
    dl = (np.where(v[:, None], X, 0.0) - np.where(v[:, None], o, 0.0))[:, :2] * v[:, None]
    n2 = (dl ** 2).sum(-1)
    return dl, np.sqrt(n2), v & (n2 >= SERVO15_DELTA_EPS ** 2)


def backproject_np(px, z, P, ref=None, *, max_dist: float = SERVO14_MAX_DIST, det_eps: float = SERVO14_DET_EPS,
                   with_reason: bool = False):
    """v14 (brief M10; spatial.backproject_plane is this function, matcher.backproject_plane its torch twin): the pixel px
    (..., 2) (u column, v row) of the upright frame the camera P maps to (P (4, 4) or (3, 4): h = P [X, Y, Z, 1], u = h_0 /
    h_2, v = h_1 / h_2 - spatial.project_ee's convention) back-projected onto the horizontal plane Z = z ((...,) or a
    scalar): two linear equations (P_0. - u P_2.) [X, Y, z, 1] = 0, (P_1. - v P_2.) [X, Y, z, 1] = 0 in (X, Y), solved by
    Cramer's rule in float64. -> (X (..., 3) float64 = [X, Y, z], valid (...,) bool[, reason (...,) int64 codes of
    BP_REASONS]). Invalid (X = NaN): a non-finite pixel / height (reason nan), |det| < det_eps (singular: the viewing ray
    parallel to the plane), the solution behind the camera (h_2 <= 0: behind), or - with ref (..., 3) given (the end
    effector) - farther than max_dist (3-D) from it (far; a non-finite ref: nan). project_ee(X) = px on every valid row."""
    p = np.asarray(px, np.float64)
    if p.shape[-1] != 2:
        raise ValueError(f'pixels must be (..., 2) (u column, v row), got {p.shape}')
    M = np.asarray(P, np.float64)
    if M.shape not in ((4, 4), (3, 4)):
        raise ValueError(f'camera matrix must be (4, 4) or (3, 4), got {M.shape}')
    zz = np.broadcast_to(np.asarray(z, np.float64), p.shape[:-1])
    r0, r1, r2 = M[0], M[1], M[2]
    u, v = p[..., 0], p[..., 1]
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        a11, a12 = r0[0] - u * r2[0], r0[1] - u * r2[1]
        a21, a22 = r1[0] - v * r2[0], r1[1] - v * r2[1]
        b1 = u * (r2[2] * zz + r2[3]) - (r0[2] * zz + r0[3])
        b2 = v * (r2[2] * zz + r2[3]) - (r1[2] * zz + r1[3])
        det = a11 * a22 - a12 * a21
        X = (b1 * a22 - a12 * b2) / det
        Y = (a11 * b2 - b1 * a21) / det
        out = np.stack([X, Y, np.array(zz, np.float64)], -1)
        hz = r2[0] * X + r2[1] * Y + r2[2] * zz + r2[3]
        reason = np.zeros(p.shape[:-1], np.int64)
        finite = np.isfinite(p).all(-1) & np.isfinite(zz)
        reason[~finite] = 1
        reason[(reason == 0) & ~(np.abs(det) >= float(det_eps))] = 2
        reason[(reason == 0) & ~(hz > 0)] = 3
        if ref is not None:
            r = np.broadcast_to(np.asarray(ref, np.float64), out.shape)
            reason[(reason == 0) & ~np.isfinite(r).all(-1)] = 1
            reason[(reason == 0) & ~(np.linalg.norm(out - r, axis=-1) <= float(max_dist))] = 4
    valid = reason == 0
    out = np.where(valid[..., None], out, np.nan)
    return (out, valid, reason) if with_reason else (out, valid)


def servo_features_v14_np(X_target, ee, kappa_a, valid, closed=None, origin=None):
    """v14 (numpy twin of matcher.servo_features_v14): X_target (B, 3) the active key state's target point (world, m),
    ee (B, 3) the RAW proprioceptive end effector, kappa_a (B,) the active candidate's kappa, valid (B,) (an active
    candidate and a valid target), closed (B,) or None (open) -> (phi (B, 5) = [min(dist, 0.6), clamp(dz, -0.6, 0.6),
    kappa_a, valid, grip_closed], u (B, 2), dist (B,), dz (B,)); d = X_target - ee, dist = sqrt(|d_xy|^2 + 1e-12) (v12's
    safe norm), u = d_xy / sqrt(|d_xy|^2 + SERVO_UNIT_EPS^2) (bounded gradient), dz = d_z. A row that is not valid (or has a
    non-finite target / end effector) has phi [0, 0, 0, 0, grip_closed], u = 0, dist = dz = 0.
    v15 servo_dir delta (brief M13; origin = P_a (B, 3), None = v14 exactly): u = delta / sqrt(|delta|^2 +
    SERVO_UNIT_EPS^2) with delta = (X - P_a)_xy (servo_delta_np; the same bounded unit as goal's), 0 on the rows whose
    |delta| < SERVO15_DELTA_EPS (they are invalid for the shift only: servo_delta_np's nonzero); dist / dz unchanged (still
    X - ee: the phase features); phi (B, 6) = the 5 entries + min(|delta|, SERVO14_DIST_CAP) (0 on an invalid row)."""
    if origin is not None:
        phi, _, dist, dz = servo_features_v14_np(X_target, ee, kappa_a, valid, closed)
        dl, dn, nz = servo_delta_np(X_target, origin, phi[:, 3] > 0)
        u = dl / np.sqrt((dl ** 2).sum(-1) + SERVO_UNIT_EPS ** 2)[:, None] * nz[:, None]
        return np.concatenate([phi, np.minimum(dn, SERVO14_DIST_CAP)[:, None]], -1), u, dist, dz
    X = np.asarray(X_target, np.float64).reshape(-1, 3)
    B = len(X)
    e = np.asarray(ee, np.float64).reshape(B, 3)
    kap = np.asarray(kappa_a, np.float64).reshape(B)
    cl = np.zeros(B) if closed is None else np.asarray(closed, bool).reshape(B).astype(np.float64)
    v = np.asarray(valid, bool).reshape(B) & np.isfinite(X).all(-1) & np.isfinite(e).all(-1)
    d = (np.where(v[:, None], X, 0.0) - np.where(v[:, None], e, 0.0)) * v[:, None]
    n2 = (d[:, :2] ** 2).sum(-1)
    dist = np.sqrt(n2 + 1e-12) * v
    u = d[:, :2] / np.sqrt(n2 + SERVO_UNIT_EPS ** 2)[:, None]
    dz = d[:, 2]
    phi = np.stack([np.minimum(dist, SERVO14_DIST_CAP), np.clip(dz, -SERVO14_DZ_CAP, SERVO14_DZ_CAP),
                    np.where(v, kap, 0.0), v.astype(np.float64), cl], -1)
    return phi, u, dist, dz


def servo_rotate_np(u, theta) -> np.ndarray:
    """v14: R(theta) u (B, 2) - u rotated by theta (rad) in the xy plane (the head's single calibration parameter)."""
    u = np.asarray(u, np.float64).reshape(-1, 2)
    c, s = math.cos(float(theta)), math.sin(float(theta))
    return np.stack([c * u[:, 0] - s * u[:, 1], s * u[:, 0] + c * u[:, 1]], -1)


def servo_shift_v14_np(g, u_rot, scale=None, valid=None, dims: str = 'xy', action_dim: int = 10) -> np.ndarray:
    """v14 (numpy twin of matcher.servo_shift_v14): the gain head's outputs g (B, n_out) (n_out = SERVO14_N_OUT[dims]),
    u_rot (B, 2) = R(theta) u, scale (A,) the action normaliser's linear scale (None = 1: no fitted normaliser), valid (B,)
    -> s (B, action_dim) in NORMALISED action units: s_xy = g_0 R(theta) u * scale[0:2] (RAW action units times the
    normaliser's scale), xyz: s_z = g_1 * scale[2]; every other dim (rot6d 3-8, gripper 9) exactly 0; invalid rows 0."""
    g = np.asarray(g, np.float64)
    ur = np.asarray(u_rot, np.float64).reshape(-1, 2)
    B, A = len(ur), int(action_dim)
    if dims not in SERVO_DIMS or A < len(SERVO_DIMS[dims]):
        raise ValueError(f'servo_dims {dims!r} for action_dim {A}')
    if g.shape != (B, SERVO14_N_OUT[dims]):
        raise ValueError(f'servo_dims {dims!r} needs g (B, {SERVO14_N_OUT[dims]}), got {g.shape}')
    sc = np.ones(A) if scale is None else np.asarray(scale, np.float64).reshape(-1)
    s = np.zeros((B, A))
    s[:, :2] = g[:, :1] * ur * sc[:2]
    if dims == 'xyz':
        s[:, 2] = g[:, 1] * sc[2]
    ok = np.ones(B, bool) if valid is None else np.asarray(valid, bool).reshape(B)
    return s * ok[:, None]


def where_features_v15_np(X_target, P_a, ee, kappa_a, valid, closed=None) -> np.ndarray:
    """v15 where_cond (brief M13; numpy twin of matcher.where_features_v15): the metric geometry of the active key state
    -> f (B, WHERE_DIM = 10) float64 = [dX_r, dY_r, dx, dy, dz, |d_r|_xy, dist_xy, kappa_a, valid, closed] with d_r = X -
    P_a (its RELOCATION from the prompt demo's own key-state point to the current back-projection, xy), d = X - ee (the
    remaining vector to it from the RAW proprioceptive end effector, xyz). Every length is clamped to +-WHERE_CLAMP (the
    two norms |d_r|_xy, dist_xy - exact - to [0, WHERE_CLAMP]) and then divided by WHERE_SCALE (0.1 m: the metric entries
    lie in [-6, 6]); kappa_a, valid (0 / 1) and closed (0 / 1) as they are. A row that is not valid (or has a non-finite X
    / P_a / ee) is all 0 except closed (valid 0). X_target (B, 3), P_a (B, 3) (NaN without an active key state), ee (B, 3)
    in m; kappa_a (B,); valid (B,); closed (B,) or None (open)."""
    X = np.asarray(X_target, np.float64).reshape(-1, 3)
    B = len(X)
    Pa = np.asarray(P_a, np.float64).reshape(B, 3)
    e = np.asarray(ee, np.float64).reshape(B, 3)
    v = (np.asarray(valid, bool).reshape(B) & np.isfinite(X).all(-1) & np.isfinite(Pa).all(-1)
         & np.isfinite(e).all(-1))
    Xv, Pv, ev = (np.where(v[:, None], a, 0.0) for a in (X, Pa, e))
    dr, d = (Xv - Pv)[:, :2], Xv - ev
    c = WHERE_CLAMP
    met = np.concatenate([np.clip(dr, -c, c), np.clip(d, -c, c), np.minimum(norm_exact_np(dr), c)[:, None],
                          np.minimum(norm_exact_np(d[:, :2]), c)[:, None]], -1) / WHERE_SCALE
    cl = np.zeros(B) if closed is None else np.asarray(closed, bool).reshape(B).astype(np.float64)
    kap = np.where(v, np.asarray(kappa_a, np.float64).reshape(B), 0.0)
    return np.concatenate([met * v[:, None], kap[:, None], v[:, None].astype(np.float64), cl[:, None]], -1)


CORR_KINDS = EXPLICIT_KINDS + ('random',)
HEAT_GRID = 7                           # heat49: q pooled to 7 x 7
CORR_LOSS_EPS = 1e-6                    # -log(q_u* / kappa + 1e-6)
TRANSIT_MIN_DISP = 0.01                 # m: below it no object "moved" in a transit run -> the object nearest the EE  # FABLE-REVIEW


def corr_order(cands: Sequence[dict], kinds: Sequence[str] = CORR_KINDS) -> np.ndarray:
    """Indices (into cands, in cands order = time order) of the explicit path's candidates: the deterministic candidate
    order of comp['kf']['corr'] and of every (B, C_e) correspondence tensor."""
    return np.asarray([j for j, c in enumerate(cands) if c['kind'] in tuple(kinds)], np.int64)


def omega_np(F_hat, n: int, alpha: float, mode: str = 'soft', thr: float = 0.25, C: Optional[int] = None) -> np.ndarray:
    """Target-region weights omega (C, n) (spec §2.9): 'soft' softmax_v(alpha F^_v); 'hard' uniform over the patches with
    F^ >= thr (none -> uniform); F_hat None -> uniform."""
    if F_hat is None:
        return np.full((int(C or 0), int(n)), 1.0 / int(n))
    Fh = np.asarray(F_hat, np.float64)
    if mode == 'soft':
        z = float(alpha) * Fh
        z = np.exp(z - z.max(-1, keepdims=True))
        return z / z.sum(-1, keepdims=True)
    if mode != 'hard':
        raise ValueError(f'omega mode {mode!r}')
    m = (Fh >= float(thr)).astype(np.float64)
    cnt = m.sum(-1, keepdims=True)
    return np.where(cnt > 0, m / np.maximum(cnt, 1.0), 1.0 / Fh.shape[-1])


def dual_softmax_q_np(Xc, Xk, omega, tau: float) -> np.ndarray:
    """Numpy twin of matcher.dual_softmax_q: Xc (B, N_c, d) current tokens, Xk (C, N_k, d) key tokens (both
    L2-normalised here), omega (C, N_k) -> q (B, C, N_c) = sum_v P_uv omega_v with P = softmax_u(S) * softmax_v(S),
    S = Xc Xk^T / tau per candidate."""
    def unit(x):
        x = np.asarray(x, np.float64)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

    def softmax(z, axis):
        z = np.exp(z - z.max(axis=axis, keepdims=True))
        return z / z.sum(axis=axis, keepdims=True)
    Qn, Kn, om = unit(Xc), unit(Xk), np.asarray(omega, np.float64)
    B, Nc = Qn.shape[:2]
    out = np.zeros((B, len(Kn), Nc))
    for c in range(len(Kn)):
        S = np.einsum('bud,vd->buv', Qn, Kn[c]) / float(tau)
        out[:, c] = (softmax(S, 1) * softmax(S, 2)) @ om[c]
    return out


def corr_stats_np(q, grid: Optional[int] = None, heat_grid: int = HEAT_GRID) -> Dict[str, np.ndarray]:
    """Numpy twin of matcher.corr_stats: q (B, C, N), N = G^2 row-major -> kappa (B, C) = sum_u q, p = q / kappa,
    m_soft (B, C, 2) = sum_u p x_u, m_hard (B, C, 2) = x_argmax (patch centres (x = column, y = row) in [0, 1]^2), H (B, C)
    = entropy(p) / log N in [0, 1], heat (B, C, heat_grid^2) = p sum-pooled to heat_grid x heat_grid (sums to 1)."""
    q = np.asarray(q, np.float64)
    B, Cn, N = q.shape
    G = int(round(math.sqrt(N))) if grid is None else int(grid)
    if G * G != N or G % int(heat_grid):
        raise ValueError(f'{N} patches are not a G x G grid divisible into {heat_grid} x {heat_grid}')
    kappa = q.sum(-1)
    p = q / np.maximum(kappa, 1e-8)[..., None]
    x = patch_centres(G)
    k = G // int(heat_grid)
    return dict(kappa=kappa, p=p, m_soft=p @ x, m_hard=x[q.argmax(-1)],
                H=-(p * np.log(np.maximum(p, 1e-12))).sum(-1) / math.log(N),
                heat=p.reshape(B, Cn, heat_grid, k, heat_grid, k).sum((3, 5)).reshape(B, Cn, -1))


# ------------------------------------------------------------------------------------------------ v14 servo_point (brief M12)
# The point of the active candidate's correspondence the v14 servo back-projects (encoder key servo_point). Coordinates:
# the patch centres of patch_centres(G) = the normalised corr coordinates x_n in [0, 1]^2 of the centre-cropped corr
# input (x = column, y = row, origin top-left; spatial.ee_coords maps a pixel there, spatial.corr_to_px back) - NOT
# [-1, 1]^2. One patch spans 1 / G (G = 14 at corr_input 224: 0.0714; G = 28 at 448: 0.0357).
# v17 (brief M15) 'p2p': the point-to-point rule - q is then NOT the dual-softmax mass but the softmax distribution of ONE
# prompt patch (the one under the projection of the candidate's own point cand_pt) over the current patches (p2p_q_np /
# matcher.p2p_q), and the point is the local5 window rule on it (corr_point_np(q, ..., 'p2p') = its 'local5' exactly)
SERVO_POINT_RULES = ('soft', 'hard', 'local3', 'local5', 'prior5', 'p2p')
SERVO_POINT_K = dict(local3=1, local5=2, prior5=2, p2p=2)  # window half-width k (patches): a (2k + 1) x (2k + 1) window
SERVO_PRIOR_PATCHES = 3                                  # prior5: the disc radius in patch spans of the 14 x 14 grid ...
SERVO_PRIOR_R = SERVO_PRIOR_PATCHES / GRID_FULL          # ... = 3 / 14 = 0.2142857 in the corr coordinates  # FABLE-REVIEW
SERVO_WRONG_MODE_PATCHES = 2                             # diag: the argmax centre > 2 patch spans (2 / G) from the label
CORR_POINT_EPS = 1e-8                                    # = corr_stats' clamp (matcher.EPS): p = q / max(kappa, eps); a
                                                         # window mass <= eps -> the argmax centre, mass 0


def corr_point_np(q, centres, grid, rule: str, prior=None, prior_r=None) -> Dict[str, np.ndarray]:
    """v14 servo_point (brief M12; numpy twin of matcher.corr_point): q (B, C, N) the dual-softmax mass of each
    candidate on the current frame's G x G patches (N = G^2, row-major: patch u = r G + c, centres[u] = x_u in the corr
    coordinates), p = q / max(kappa, CORR_POINT_EPS) (kappa = sum_u q_u, = corr_stats_np) -> dict(point (B, C, 2), mass
    (B, C), idx (B, C) the patch the window is centred on (the argmax), prior_ok (B, C) bool) by `rule`:
      soft    point = sum_u p_u x_u (= corr_stats_np's m_soft), mass = 1;
      hard    point = x_{u*} (u* = argmax_u q_u, = m_hard), mass = p_{u*};
      local3 / local5   the window W = {u : |r_u - r*| <= k, |c_u - c*| <= k} (k = 1 / 2; clipped at the borders) around
              the argmax (r*, c*): point = sum_W p_u x_u / sum_W p_u, mass = sum_W p_u; a window mass <= CORR_POINT_EPS
              (kappa ~ 0) -> point = x_{u*}, mass 0;
      prior5  local5 with the argmax AND the window restricted to the disc D = {u : |x_u - prior| <= prior_r} (prior (B,
              C, 2) or broadcastable, in the corr coordinates; prior_r None = SERVO_PRIOR_R); a row whose disc is empty
              (a non-finite prior, no centre within prior_r) -> local5 for that row, prior_ok False;
      p2p     (brief M15) local5 exactly - the caller passes the single-query distribution of p2p_q_np as q.
    float64; ties -> the first index (np.argmax = torch.argmax)."""
    if rule not in SERVO_POINT_RULES:
        raise ValueError(f'servo_point must be one of {SERVO_POINT_RULES}, got {rule!r}')
    q = np.asarray(q, np.float64)
    if q.ndim != 3:
        raise ValueError(f'q must be (B, C, N), got {q.shape}')
    B, Cn, N = q.shape
    G = int(grid)
    if G < 1 or G * G != N:
        raise ValueError(f'{N} patches are not a {G} x {G} grid')
    x = np.asarray(centres, np.float64)
    if x.shape != (N, 2):
        raise ValueError(f'centres must be ({N}, 2), got {x.shape}')
    kappa = q.sum(-1)
    p = q / np.maximum(kappa, CORR_POINT_EPS)[..., None]
    idx_g = q.argmax(-1)
    prior_ok = np.zeros((B, Cn), bool)
    if rule == 'soft':
        return dict(point=p @ x, mass=np.ones((B, Cn)), idx=idx_g, prior_ok=prior_ok)
    if rule == 'hard':
        return dict(point=x[idx_g], mass=np.take_along_axis(p, idx_g[..., None], -1)[..., 0], idx=idx_g,
                    prior_ok=prior_ok)
    k = SERVO_POINT_K[rule]
    idx, allowed = idx_g, np.ones((B, Cn, N), bool)
    if rule == 'prior5':
        if prior is None:
            raise ValueError('servo_point prior5 needs the prior point (B, C, 2) in the corr coordinates')
        r = SERVO_PRIOR_R if prior_r is None else float(prior_r)
        pr = np.broadcast_to(np.asarray(prior, np.float64), (B, Cn, 2))
        fin = np.isfinite(pr).all(-1)
        d2 = ((x[None, None] - np.where(fin[..., None], pr, 0.0)[..., None, :]) ** 2).sum(-1)       # (B, C, N)
        disc = fin[..., None] & (d2 <= r * r)
        prior_ok = disc.any(-1)
        idx = np.where(prior_ok, np.where(disc, q, -np.inf).argmax(-1), idx_g)
        allowed = disc | ~prior_ok[..., None]
    u = np.arange(N)
    r0, c0 = idx // G, idx % G
    win = (np.abs(u // G - r0[..., None]) <= k) & (np.abs(u % G - c0[..., None]) <= k) & allowed
    w = np.where(win, p, 0.0)
    mass = w.sum(-1)
    ok = mass > CORR_POINT_EPS
    point = np.where(ok[..., None], (w @ x) / np.maximum(mass, CORR_POINT_EPS)[..., None], x[idx])
    return dict(point=point, mass=np.where(ok, mass, 0.0), idx=idx, prior_ok=prior_ok)


# ------------------------------------------------------------------------------------------------ v17 (brief M15)
EE_FRAME_Z_TOL = 1e-6                  # m: |P_a,z - X_a,z| on a valid anchor row (X_a lies on the plane z = P_a,z)
EE_FRAME_BIG = 0.05                    # m: the train log's ee_frame_shift_big_frac = valid rows with |shift_xy| > 5 cm


def p2p_query_idx_np(points, camera, side: int, off: int, src: int, model: int, grid: int) -> np.ndarray:
    """v17 servo_point p2p (numpy twin of KSP11ObsEncoder._p2p_query): world points (..., 3) (each explicit candidate's
    cand_pt) -> the row-major patch index (...,) int64 on the grid x grid corr grid of the PROMPT key frame they project
    into, -1 when the projection is invalid (non-finite, behind the camera) or falls outside the centre crop. The chain
    is spatial.project_ee (pixel (u col, v row) of the camera's upright `src` frame) -> x_n = (px model / src - off) /
    side (spatial.ee_coords: the corr coordinates [0, 1)^2 of the centre-cropped corr input, (side, off) =
    spatial.center_crop_box) -> (row, col) = floor(x_n,y G), floor(x_n,x G) (spatial.patch_of_pixel's rule)."""
    p = np.asarray(points, np.float64)
    if p.shape[-1] != 3:
        raise ValueError(f'p2p points must be (..., 3), got {p.shape}')
    M = np.asarray(camera, np.float64)
    if M.shape not in ((4, 4), (3, 4)):
        raise ValueError(f'camera matrix must be (4, 4) or (3, 4), got {M.shape}')
    h = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1) @ M.T
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = h[..., :2] / h[..., 2:3]
        xn = (uv * (float(model) / float(src)) - float(off)) / float(side)
        ok = (np.isfinite(xn).all(-1) & (h[..., 2] > 0) & (xn >= 0.0).all(-1) & (xn < 1.0).all(-1))
    G = int(grid)
    cr = np.clip(np.floor(np.where(ok[..., None], xn, 0.0) * G), 0, G - 1).astype(np.int64)
    return np.where(ok, cr[..., 1] * G + cr[..., 0], -1).astype(np.int64)


def p2p_query_patch_np(P, camera, side: int, off: int, src: int, model: int, grid: int = GRID_FULL):
    """v17 servo_point p2p: ONE world point P (3,) -> (row, col) of the prompt key frame's patch under its projection, or
    None (invalid / outside the grid). p2p_query_idx_np for a single point (grid: the corr grid side - brief M15 left it
    out of the signature; 14 at corr_input 224)."""
    u = int(p2p_query_idx_np(np.asarray(P, np.float64).reshape(3), camera, side, off, src, model, grid))
    return None if u < 0 else (u // int(grid), u % int(grid))


def p2p_q_np(Xc, Xk, idx, tau: float) -> np.ndarray:
    """v17 servo_point p2p (numpy twin of matcher.p2p_q): Xc (B, N, d) current tokens, Xk (C, N_k, d) prompt key tokens
    (both L2-normalised here, as dual_softmax_q_np), idx (C,) the query patch of each candidate (-1 = none) -> q (B, C, N)
    = softmax_u(<Xc_u, Xk[c, idx_c]> / tau): ONE query patch's similarity distribution over the current patches (a row
    that sums to 1; the footprint omega is not applied and there is no second softmax direction - a single query patch
    has none); candidates with idx -1 -> an all-zero row (corr_point then gives mass 0)."""
    def unit(x):
        x = np.asarray(x, np.float64)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    Qn, Kn = unit(Xc), unit(Xk)
    idx = np.asarray(idx, np.int64).reshape(-1)
    B, N = Qn.shape[:2]
    out = np.zeros((B, len(idx), N))
    for c, u in enumerate(idx):
        if u < 0:
            continue
        s = Qn @ Kn[c, u] / float(tau)                                  # (B, N)
        s = np.exp(s - s.max(-1, keepdims=True))
        out[:, c] = s / s.sum(-1, keepdims=True)
    return out


def p2p_point_np(q, centres, grid, query_ok, min_mass: float = 0.0) -> Dict[str, np.ndarray]:
    """v17 servo_point p2p (numpy twin of KSP11ObsEncoder._servo14_p2p after p2p_q): corr_point_np(q, centres, grid,
    'p2p') (= local5 on the single-query distribution) + valid (B, C) = the candidate has a query patch (query_ok (C,)
    or (B, C)) and the window mass >= min_mass (p2p_min_mass); the point is NaN on the invalid entries (the encoder's
    back-projection then marks them invalid)."""
    o = corr_point_np(q, centres, grid, 'p2p')
    qo = np.broadcast_to(np.asarray(query_ok, bool), o['mass'].shape)
    valid = qo & (o['mass'] >= float(min_mass))
    return dict(o, point=np.where(valid[..., None], o['point'], np.nan), valid=valid)


def ee_frame_edit_np(ee_norm, X, P, valid, scale=None):
    """v17 ee_frame anchor (numpy twin of KSP11ObsEncoder._ee_frame_edit): the normalised current ee_pos window ee_norm
    (B, T, 3) (BPP's normaliser applied: N(ee) = ee scale + offset per dim), the anchor X_a (B, 3) (the v14 geometry's
    back-projected point, on the plane z = P_a,z), the prompt's key-state end effector P_a (B, 3), valid (B,) (a valid
    anchor), scale (3,) the normaliser's per-dim linear coefficient (None = 1) -> (edited (B, T, 3), shift (B, 3)):
    shift = P_a - X_a on the valid rows with z forced to 0 (|shift_z| < EE_FRAME_Z_TOL is checked: ValueError), 0
    elsewhere; edited = N(ee) + scale * shift on EVERY obs step of the valid rows (= N(ee - X_a + P_a) in x / y: the map
    is affine), N(ee) bit for bit on the invalid rows."""
    e = np.asarray(ee_norm, np.float64)
    if e.ndim != 3 or e.shape[-1] != 3:
        raise ValueError(f'ee_norm must be (B, T, 3), got {e.shape}')
    v = np.asarray(valid, bool).reshape(-1)
    Xa, Pa = np.asarray(X, np.float64).reshape(-1, 3), np.asarray(P, np.float64).reshape(-1, 3)
    d = np.where(v[:, None], np.where(v[:, None], Pa, 0.0) - np.where(v[:, None], Xa, 0.0), 0.0)
    if v.any() and not (np.abs(d[v, 2]) < EE_FRAME_Z_TOL).all():
        raise ValueError(f'ee_frame anchor: |P_a,z - X_a,z| >= {EE_FRAME_Z_TOL} on a valid row (X_a must lie on the plane '
                         f'z = P_a,z): {d[v, 2].tolist()}')
    d[:, 2] = 0.0
    s = np.ones(3) if scale is None else np.asarray(scale, np.float64).reshape(3)
    out = np.where(v[:, None, None], e + (s * d)[:, None, :], e)
    return out, d


def aux_loss_np(q, target, eps: float = CORR_LOSS_EPS) -> float:
    """Numpy twin of matcher.Correspondence.aux_loss: mean over target >= 0 of -log(q_u* / kappa + eps); 0 without a
    label."""
    q = np.asarray(q, np.float64)
    t = np.asarray(target, np.int64)
    ok = t >= 0
    if not ok.any():
        return 0.0
    p = q / np.maximum(q.sum(-1, keepdims=True), 1e-8)
    pt = np.take_along_axis(p, np.maximum(t, 0)[..., None], -1)[..., 0]
    return float(-np.log(pt[ok] + eps).mean())


# ------------------------------------------------------------------------------------------------ v11.2 offset readout
# The Fourier table of the explicit readout (= ksp11.matcher.FOURIER_FREQS, ksp10's u_freqs: 8 frequencies geometric in
# [0.5, 8] cycles per image side); an offset m - e in [-1, 1]^2 is one turn of the lowest frequency, so its (sin, cos)
# pair stays one-to-one.
FOURIER_FREQS = LY10.geometric(0.5, 8.0, 8)
# v11.2 readout_offset (spec §2.10 (a), brief M3 Part A): per candidate [Fourier_8(m_soft - e) 32; Fourier_8(m_hard - e)
# 32; the raw m_soft - e 2; e_valid 1]. The raw difference is the SOFT one (the 2 values of the brief; m_hard - e
# is in the Fourier block only)                                                                    # FABLE-REVIEW
OFFSET_FEATURES = 2 * 4 * len(FOURIER_FREQS) + 2 + 1


def fourier2d_np(m, freqs=FOURIER_FREQS) -> np.ndarray:
    """Numpy twin of ksp11.matcher.fourier2d: m (..., 2) -> (..., 4 F) [sin(2 pi f x); cos(2 pi f x); sin(2 pi f y);
    cos(2 pi f y)] (float64)."""
    a = 2.0 * math.pi * np.asarray(m, np.float64)[..., None] * np.asarray(freqs, np.float64)      # (..., 2, F)
    return np.concatenate([np.sin(a[..., 0, :]), np.cos(a[..., 0, :]), np.sin(a[..., 1, :]), np.cos(a[..., 1, :])],
                          -1)


def offset_features_np(m_soft, m_hard, e=None, e_valid=None) -> np.ndarray:
    """Numpy twin of ksp11.matcher.offset_features: m_soft / m_hard (B, C, 2) matched locations in the normalised corr
    coordinates, e (B, 2) the end effector's (None = no end effector: every row invalid, e.g. the wrist view), e_valid
    (B,) bool or None (= every finite e) -> (B, C, OFFSET_FEATURES) [Fourier_8(m_soft - e); Fourier_8(m_hard - e);
    m_soft - e; 1]; a row with an invalid / non-finite e gets ALL zeros (the flag 0 included), so the MLP can tell."""
    ms, mh = np.asarray(m_soft, np.float64), np.asarray(m_hard, np.float64)
    B, Cn = ms.shape[:2]
    out = np.zeros((B, Cn, OFFSET_FEATURES))
    if e is None:
        return out
    e = np.asarray(e, np.float64).reshape(B, 2)
    ok = np.isfinite(e).all(-1) & (np.ones(B, bool) if e_valid is None else np.asarray(e_valid, bool).reshape(B))
    if not ok.any():
        return out
    d_soft, d_hard = ms[ok] - e[ok][:, None], mh[ok] - e[ok][:, None]
    out[ok] = np.concatenate([fourier2d_np(d_soft), fourier2d_np(d_hard), d_soft, np.ones(d_soft.shape[:-1] + (1,))],
                             -1)
    return out


def transit_object(obj_pos, ee_pos, s: int, e: int, n: int, n_obj: Optional[int] = None,
                   min_disp: float = TRANSIT_MIN_DISP) -> int:
    """Object index of a transit run s..e (spec §2.9 aux-loss labels): obj_pos (n, n_obj, 3) per PROMPT chunk (its 1 Hz
    frame), ee_pos (n, 3) or None. The object with the largest displacement between the run's candidate frames (chunk s
    = transit_start and chunk e + 1, or e at the very end = transit_end); when nothing moved >= min_disp, the object
    nearest the EE at chunk s; -1 when neither is known (NaN positions are ignored).             # FABLE-REVIEW"""
    P = np.asarray(obj_pos, np.float64)
    if P.ndim != 3 or P.shape[0] != int(n) or P.shape[-1] != 3:
        raise ValueError(f'obj_pos must be (n = {n}, n_obj, 3), got {P.shape}')
    m = P.shape[1] if n_obj is None else min(int(n_obj), P.shape[1])
    if m <= 0:
        return -1
    a = int(s)
    b = int(e) + 1 if int(e) + 1 < int(n) else int(e)
    d = np.linalg.norm(P[b, :m] - P[a, :m], axis=-1)
    if np.isfinite(d).any() and float(np.nanmax(d)) >= float(min_disp):
        return int(np.nanargmax(d))
    if ee_pos is not None:
        E = np.asarray(ee_pos, np.float64).reshape(-1, 3)
        if len(E) == int(n):
            dist = np.linalg.norm(P[a, :m] - E[a][None], axis=-1)
            if np.isfinite(dist).any():
                return int(np.nanargmin(dist))
    return -1


def candidate_objects(cands: Sequence[dict], sel, phase, *, event_obj=None, obj_pos=None, ee_pos=None,
                      n_obj: Optional[int] = None) -> np.ndarray:
    """(len(sel),) int64 object index of the selected candidates (corr_order), -1 = none: native events -> event_obj[e]
    with e = the candidate's `event` = its index among the block's VALID events (event_obj = the block's
    obj_idx[valid]; -1 unknown); transit_start / transit_end -> transit_object of their run (needs obj_pos (n, n_obj, 3)
    per prompt chunk); random / first / last -> -1. Indices >= n_obj -> -1."""
    runs = transit_runs(phase)
    n = len(np.asarray(phase).reshape(-1))
    ev = None if event_obj is None else np.asarray(event_obj, np.int64).reshape(-1)
    out = np.full(len(sel), -1, np.int64)
    for k, j in enumerate(np.asarray(sel, np.int64).reshape(-1)):
        c = cands[int(j)]
        if c['is_native'] and ev is not None and c.get('event') is not None and int(c['event']) < len(ev):
            out[k] = int(ev[int(c['event'])])
        elif c['kind'] in ('transit_start', 'transit_end') and obj_pos is not None:
            s, e = runs[int(c['transit'])]
            out[k] = transit_object(obj_pos, ee_pos, s, e, n, n_obj)
    if n_obj is not None:
        out[out >= int(n_obj)] = -1
    return out


# ------------------------------------------------------------------------------------------------ the ksp11_kf block
def seed_from_uid(prompt_uid: str) -> np.ndarray:
    """Evaluation seed bytes of the random controls: sha256(prompt uid)[:8] (brief §0)."""
    return np.frombuffer(hashlib.sha256(str(prompt_uid).encode()).digest()[:8], np.uint8).copy()


def rng_from_seed(seed_bytes) -> np.random.Generator:
    """np.random.default_rng(int.from_bytes(seed_bytes[:8], 'little')): with seed_from_uid this is exactly the brief's
    np.random.default_rng(int.from_bytes(hashlib.sha256(prompt_uid.encode()).digest()[:8], 'little'))."""
    b = bytes(np.asarray(seed_bytes, np.uint8).reshape(-1)[:8].tolist())
    return np.random.default_rng(int.from_bytes(b, 'little'))


def pack_events(events: Sequence[Tuple[int, str]], agentview, wrist, *, seed, src_map=None, chunk_n: int = 20,
                n_max: int = N_KF_MAX, n_detected: Optional[int] = None, world=None, has_world=None, obj_idx=None,
                obj_pos_chunks=None, ee_pos_chunks=None, n_obj: Optional[int] = None, ee_events=None,
                ee_pos_events=None) -> dict:
    """Fixed-size event block of one prompt (brief §6), numpy: steps / src_chunk / kind (n_max,) int64 (-1 = padding),
    valid (n_max,) bool, agentview / wrist (n_max, 3, H, W) float32 (the native frames of the first n_max events,
    decoded like the 1 Hz prompt frames, NO image transform; zeros = padding), seed (8,) uint8 (random controls),
    src_map (n,) int64 source chunk of every prompt chunk (or absent), n_events (1,) int64 = events detected (before
    truncation to n_max).                                                                           # FABLE-REVIEW
    v11.1 optional fields (spec §2.9; each absent unless given - blocks of older callers are unchanged):
      agentview_world (n_max, 3, H, W) float32 [0, 1]  the robot-free world view at each native event step, upright and
                                     at the agentview frame size like the 1 Hz prompt frames; zeros where has_world
                                     is False / padding. Given with `world` (rows aligned with `events`) and / or
                                     `has_world` (default: every given row True); a block that has one has both.
      has_world (n_max,) bool        a world-view frame exists for the event (False = padding / no world view)
      obj_idx (n_max,) int64         the manipulated object of each event (the object nearest the end effector at the
                                     event step, simulator labels) as an index into the TASK's obj_names order; -1 =
                                     unknown / padding. TRAINING ONLY (no simulator label reaches the policy at eval)
      obj_pos_chunks (n, n_obj, 3) float32, ee_pos_chunks (n, 3) float32   object / end-effector positions at the
                                     prompt's chunk frames (n = len(src_map)); NaN = unknown (chunk of another demo)
      n_obj (1,) int64               objects of the task (obj_names stay out of the block: dataset attribute / eval
                                     trial record)                                                  # FABLE-REVIEW
    v14 servo_z_at event (brief M11):
      ee_events (n_max, 3) float32   the prompt demo's OWN full-rate proprioceptive ee_pos at each packed native event
                                     step (rows aligned with `events`; ksp11.eval.keyframe_block(ee_pos=...)): the
                                     same source class as the gripper width that detects the events - NOT a label.
                                     PRESENT IN EVERY BLOCK (fixed layout): all NaN when not given, NaN on padding
      ee_pos_events (n_max, 3) float32   the simulator labels' end effector at the same steps (NaN = unknown /
                                     padding). TRAINING ONLY (a label field: the policy's 1e-3 check of ee_events)
                                                                                                    # FABLE-REVIEW"""
    events = list(events)[:int(n_max)]
    E = len(events)
    av = np.asarray(agentview, np.float32)
    wr = np.asarray(wrist, np.float32)
    if E and (len(av) < E or len(wr) < E):
        raise ValueError(f'{E} events but {len(av)} agentview / {len(wr)} wrist frames')
    shape = av.shape[1:] if E else (wr.shape[1:] if len(wr) else (3, 224, 224))
    out = dict(steps=np.full(n_max, -1, np.int64), src_chunk=np.full(n_max, -1, np.int64),
               kind=np.full(n_max, -1, np.int64), valid=np.zeros(n_max, bool),
               agentview=np.zeros((n_max,) + tuple(shape), np.float32),
               wrist=np.zeros((n_max,) + tuple(shape), np.float32),
               seed=np.asarray(seed, np.uint8).reshape(-1)[:8].copy(),
               n_events=np.asarray([len(events) if n_detected is None else int(n_detected)], np.int64))
    for j, (s, kind) in enumerate(events):
        out['steps'][j] = int(s)
        out['src_chunk'][j] = int(s) // int(chunk_n)
        out['kind'][j] = type_index(kind)
        out['valid'][j] = True
        out['agentview'][j] = av[j]
        out['wrist'][j] = wr[j]
    if src_map is not None:
        out['src_map'] = np.asarray(src_map, np.int64).reshape(-1)
    if world is not None or has_world is not None:
        hw = np.zeros(n_max, bool)
        if has_world is not None:
            h = np.asarray(has_world, bool).reshape(-1)[:E]
            if len(h) < E:
                raise ValueError(f'has_world has {len(h)} entries for {E} events')
            hw[:E] = h
        elif world is not None:
            hw[:E] = True
        aw = np.zeros((n_max,) + tuple(shape), np.float32)
        if hw.any():
            wv = None if world is None else np.asarray(world, np.float32)
            if wv is None or len(wv) < E:
                raise ValueError(f'{int(hw.sum())} events have a world view but {0 if wv is None else len(wv)} '
                                 'world frames were given')
            if tuple(wv.shape[1:]) != tuple(shape):
                # the policy crops key frames with BPP's fixed-size camera transform: same size as agentview
                raise ValueError(f'world frames {tuple(wv.shape[1:])} must have the agentview frame shape {shape}')
            aw[:E][hw[:E]] = wv[:E][hw[:E]]
        out['agentview_world'], out['has_world'] = aw, hw
    if obj_idx is not None:
        oi = np.full(n_max, -1, np.int64)
        o = np.asarray(obj_idx, np.int64).reshape(-1)[:E]
        if len(o) < E:
            raise ValueError(f'obj_idx has {len(o)} entries for {E} events')
        oi[:E] = o
        out['obj_idx'] = oi
    n_ch = None if src_map is None else len(out['src_map'])
    for name, arr, tail in (('obj_pos_chunks', obj_pos_chunks, 2), ('ee_pos_chunks', ee_pos_chunks, 1)):
        if arr is None:
            continue
        a = np.asarray(arr, np.float32)
        if a.ndim != tail + 1 or a.shape[-1] != 3 or (n_ch is not None and len(a) != n_ch):
            raise ValueError(f'{name} shape {a.shape} (expected ({n_ch}{", n_obj" if tail == 2 else ""}, 3))')
        out[name] = a
    if n_obj is not None:
        out['n_obj'] = np.asarray([int(n_obj)], np.int64)
        if 'obj_pos_chunks' in out and out['obj_pos_chunks'].shape[1] != int(n_obj):
            raise ValueError(f"obj_pos_chunks has {out['obj_pos_chunks'].shape[1]} objects, n_obj = {n_obj}")
    # v14 servo_z_at event (brief M11): ee_events always (NaN = not given / padding), ee_pos_events only when given
    for name, arr in (('ee_events', ee_events), ('ee_pos_events', ee_pos_events)):
        if arr is None and name == 'ee_pos_events':
            continue
        a = np.full((int(n_max), 3), np.nan, np.float32)
        if arr is not None:
            v = np.asarray(arr, np.float32)
            v = v.reshape(0, 3) if v.size == 0 else v
            if v.ndim != 2 or v.shape[-1] != 3 or len(v) < E:
                raise ValueError(f'{name} shape {v.shape} for {E} events (expected (E, 3), rows aligned with the events)')
            a[:E] = v[:E]
        out[name] = a
    return out


def unpack_events(block: dict, detail: bool = False) -> List:
    """[(step, kind)] of the valid entries of a (numpy) ksp11_kf block, in block order. detail True: one dict per
    valid event instead - step, kind, row (its block slot), has_world (None when the block has no world view field),
    obj_idx (None when the block carries no labels; -1 = unknown), v14 (brief M11) ee (the row's ee_events as 3 floats,
    NaN when the block was built without ee_pos; None for a block without the field)."""
    steps = np.asarray(block['steps']).reshape(-1)
    kind = np.asarray(block['kind']).reshape(-1)
    valid = np.asarray(block['valid']).reshape(-1).astype(bool)
    if not detail:
        return [(int(s), KINDS[int(k)]) for s, k, v in zip(steps, kind, valid) if v]
    hw = block.get('has_world')
    hw = None if hw is None else np.asarray(hw).reshape(-1).astype(bool)
    oi = block.get('obj_idx')
    oi = None if oi is None else np.asarray(oi).reshape(-1).astype(np.int64)
    ee = block.get('ee_events')
    ee = None if ee is None else np.asarray(ee, np.float64).reshape(-1, 3)
    return [dict(step=int(steps[j]), kind=KINDS[int(kind[j])], row=int(j),
                 has_world=None if hw is None else bool(hw[j]), obj_idx=None if oi is None else int(oi[j]),
                 ee=None if ee is None else [float(x) for x in ee[j]])
            for j in np.flatnonzero(valid)]


# ------------------------------------------------------------------------------------------------ v14 servo_z_at
SERVO_Z_AT = ('chunk', 'event')        # encoder servo_z_at (brief M11): the height / 'corr' point of a native candidate


def servo_cand_points(cands: Sequence[dict], prompt_ee, ee_events=None, rows=None, z_at: str = 'chunk'
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """v14 (brief M11): the per-candidate point of the metric servo (C, 3) float64 - its z is the target plane's height
    z_c, the whole point is the 'corr' knockout's target - and (C,) bool: the point is the event-step one. Candidate j:
    under z_at 'event' and c['is_native']: ee_events[rows[c['event']]] (the prompt demo's own full-rate end effector AT
    the key-state event step; rows = the block row of the e-th valid event, np.flatnonzero(block valid), as
    policy._compile_keyframes' frames()); otherwise (a 1 Hz candidate, or z_at 'chunk'): prompt_ee[c['chunk']] (the
    prompt's RAW obs ee_pos of the candidate's chunk = M10's rule bit for bit). prompt_ee (n, 3). Under 'event' a native
    candidate without a finite ee_events row (a block built without ee_pos, or a row index outside it) is a ValueError
    naming the candidate: never a silent fall back to the chunk height.                             # FABLE-REVIEW"""
    if z_at not in SERVO_Z_AT:
        raise ValueError(f'servo_z_at must be one of {SERVO_Z_AT}, got {z_at!r}')
    pe = np.asarray(prompt_ee, np.float64).reshape(-1, 3)
    ev = None if ee_events is None else np.asarray(ee_events, np.float64).reshape(-1, 3)
    r = None if rows is None else np.asarray(rows, np.int64).reshape(-1)
    C = len(cands)
    pts = np.full((C, 3), np.nan, np.float64)
    from_event = np.zeros(C, bool)
    for j, c in enumerate(cands):
        if z_at == 'event' and c['is_native']:
            e = int(c['event'])
            row = None if r is None or not 0 <= e < len(r) else int(r[e])
            p = None if ev is None or row is None or not 0 <= row < len(ev) else ev[row]
            if p is None or not np.isfinite(p).all():
                raise ValueError(f"ksp11 servo_z_at event: native candidate {j} ({c['kind']} at source step {c['step']}, "
                                 f'event {e}, block row {row}) has no finite ee_events row '
                                 f'({"no ee_events field" if ev is None else "NaN" if p is not None else "no row"}): '
                                 "the ksp11_kf block was built without the prompt demo's ee_pos (ksp11.eval."
                                 'keyframe_block(ee_pos=...): training data.source_lowdim, evaluation accessor.lowdim)')
            pts[j], from_event[j] = p, True
        else:
            ch = int(c['chunk'])
            if not 0 <= ch < len(pe):
                raise ValueError(f'ksp11 servo v14: candidate {j} chunk {ch} outside the prompt ee_pos ({len(pe)} chunks)')
            pts[j] = pe[ch]
    return pts, from_event


def ee_events_label_err(ee_events, ee_pos_events, steps=None, tol: float = 1e-3) -> Optional[float]:
    """v14 servo_z_at event, TRAINING check (brief M11; as policy._prompt_ee for the chunks): the block's ee_events (the
    prompt demo's proprioception at the native event steps) against the labels' ee_pos_events (labels.ee_at at the same
    stored steps), both (n_max, 3). Every row where both are finite must agree within tol (m) -> ValueError naming the
    event row, its step and both values (the replay and the label file disagree at the event steps: check the data,
    do not loosen tol). -> the largest |difference| (max-norm) over those rows, or None without one."""
    a = np.asarray(ee_events, np.float64).reshape(-1, 3)
    b = np.asarray(ee_pos_events, np.float64).reshape(-1, 3)
    if a.shape != b.shape:
        raise ValueError(f'ksp11 servo_z_at event: ee_events {a.shape} vs the labels\' ee_pos_events {b.shape}')
    both = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
    if not both.any():
        return None
    err = np.abs(a[both] - b[both]).max(-1)
    worst = float(err.max())
    if worst > float(tol):
        i = int(np.flatnonzero(both)[int(np.argmax(err))])
        st = None if steps is None else int(np.asarray(steps).reshape(-1)[i])
        raise ValueError(f'ksp11 servo_z_at event: the prompt demo\'s ee_pos and the labels\' ee_pos_events differ by '
                         f'{worst:.4g} m (> {tol}) at event row {i} (step {st}; ee_pos {a[i].round(4).tolist()}, labels '
                         f'{b[i].round(4).tolist()}): the replay and the label file disagree at the event steps')
    return worst


__all__ = ['KINDS', 'KIND_INDEX', 'EXPLICIT_KINDS', 'NATIVE_KINDS', 'PRIORITY', 'N_KF_MAX', 'GRID_FULL', 'GRID_POOL',
           'type_index', 'EVENT_RULES', 'ONSET_FRACTION', 'OPEN_ONSET_WINDOW', 'gripper_events_v111_raw', 'pair_filter',
           'gripper_events_v111', 'gripper_event_steps', 'event_rule_stats', 'event_rule_record', 'check_event_rule',
           'gripper_width', 'transit_runs', 'candidates', 'kinds_array',
           'count_kinds', 'patch_change_norms', 'FOOTPRINT_MODES', 'run_in_hold', 'TAU_HOLD', 'HOLD_LOOKBACK', 'DST_KINDS',
           'ORIGIN_KINDS', 'CORR_DST_FRAMES', 'hold_pairs', 'corr_key_chunk', 'corr_key_chunks', 'footprint_source',
           'footprints', 'footprint_hat', 'upsample_footprint', 'pool_footprints', 'budget', 'tokens_after_budget',
           'patch_centres', 'sinusoidal_2d_np', 'frac', 'select_explicit_np', 'CORR_KINDS', 'HEAT_GRID',
           'CORR_LOSS_EPS', 'TRANSIT_MIN_DISP', 'corr_order', 'omega_np', 'dual_softmax_q_np', 'corr_stats_np',
           'aux_loss_np', 'FOURIER_FREQS', 'OFFSET_FEATURES', 'fourier2d_np', 'offset_features_np', 'transit_object',
           'candidate_objects', 'seed_from_uid', 'rng_from_seed', 'pack_events', 'unpack_events',
           'GATE_TARGET_RADIUS', 'SERVO_PER_KIND', 'SERVO_PHI_DIM', 'select_explicit_soft_np', 'selection_weights_np',
           'gate_targets_np', 'gate_loss_np', 'servo_features_np', 'servo_coef_np', 'SERVO_Z_AT', 'servo_cand_points',
           'ee_events_label_err', 'SERVO_POINT_RULES', 'SERVO_POINT_K', 'SERVO_PRIOR_PATCHES', 'SERVO_PRIOR_R',
           'SERVO_WRONG_MODE_PATCHES', 'CORR_POINT_EPS', 'corr_point_np', 'WHERE_DIM', 'WHERE_SCALE', 'WHERE_CLAMP',
           'WHERE_BIG', 'SERVO15_PHI_DIM', 'SERVO15_DELTA_EPS', 'norm_exact_np', 'servo_delta_np', 'where_features_v15_np',
           'EE_FRAME_Z_TOL', 'EE_FRAME_BIG', 'p2p_query_idx_np', 'p2p_query_patch_np', 'p2p_q_np', 'p2p_point_np',
           'ee_frame_edit_np']
