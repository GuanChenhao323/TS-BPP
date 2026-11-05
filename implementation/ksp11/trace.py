"""KSP v11 slow-path trace summaries (pure numpy; CPU tests). Imported by ksp11.eval (attach_keyframes, engine).

Per-call encoder trace (KSP11ObsEncoder._trace, batched over envs): ksp11_gates (2,) = (tanh a_1, tanh a_2), ksp11_a (2,),
ksp11_g (C,), ksp11_kind (C,), ksp11_chunk (C,), ksp11_budget, ksp11_n_transit, ksp11_n_events, ksp11_kappa (B, C),
ksp11_m (B, C, 2), ksp11_valid (B, 5), [ksp11_kappa_w (B, C_W), ksp11_m_w (B, C_W, 2), ksp11_valid_w], ksp11_attn_kind
(B, 7) last-block cross-attention mass per candidate kind (agentview; heads and current patches averaged).
v11.1 (corr frozen / learned_aux): kappa / m (= m_soft) / m_hard (B, C, 2) / H (B, C) (+ _w) come from the explicit
correspondence and are NaN for the candidates outside it (first / last; wrist frames of other kinds): every statistic
below skips NaN entries (a kind without any finite entry -> None). v11.2 readout_offset: ksp11_e (B, 2) / ksp11_e_valid
(B,) = the end effector in the corr coordinates the offsets were taken from (stacked per call as e / e_valid). v12
servo_residual: ksp11_servo_shift (B, action_dim) the applied shift W phi (normalised action units; 0 under the 'servo'
knockout) and ksp11_servo_phi (B, 22) (stacked as servo_shift / servo_phi; summary servo_shift_rms / servo_shift_mean).
v13 servo_version v13: ksp11_servo_phi is (B, 6); + ksp11_servo_active (B,) the active key state as a prompt candidate
index (aligned with ksp11_kind; -1 = none) and ksp11_servo_closed (B,) the gripper phase (stacked as servo_active /
servo_closed; summary servo_active_frac / servo_closed_frac).
v14 servo_version v14 (brief M10): no ksp11_servo_phi (its layout differs); + ksp11_servo_target (B, 3) the world target
point (NaN on invalid rows), ksp11_servo_u (B, 2) the direction after R(theta), ksp11_servo_dist / ksp11_servo_dz (B,) (NaN
on invalid rows), ksp11_servo_g (B, n_out) the gain head's outputs, ksp11_servo_valid (B,) (stacked without the prefix;
summary servo_valid_frac / servo_dist_mean). brief M12 (servo_point): no new trace key (ksp11_servo_target already is the
back-projection of the configured rule's point); train-log columns V14_LOG_KEYS (+ the per-rule far cosines, the window
mass, the prior-disc fraction) and V14_ORACLE_LOG_KEYS (only with the training label rows).
v15 (brief M13) where_cond on: + ksp11_where_delta (B, 2) = the active key state's relocation X - P_a (m; NaN on invalid
rows) and ksp11_where_valid (B,) (stacked as where_delta / where_valid; summary where_valid_frac / where_delta_mean);
servo_shift off: no ksp11_servo_g. Train-log columns V15_LOG_KEYS, V15_ORACLE_LOG_KEYS (label rows only),
V15_DELTA_LOG_KEYS (servo_dir delta); V14_HEAD_LOG_KEYS = the v14 columns absent under servo_shift off.
v17 (brief M15) ee_frame anchor: V17_TRACE_KEYS (stacked as ee_frame_valid / ee_frame_shift / anchor_X / anchor_P /
anchor_kind; summary ee_frame_valid_frac / ee_frame_shift_mean); train-log V17_LOG_KEYS, V17_ORACLE_LOG_KEYS (label rows
only); servo_point p2p joins SERVO_POINT_RULES (servo_cos_far_p2p, servo_pt_err_p2p).
summarize_trace11(t, rows, b) -> npz-ready arrays of env b (written as ksp11_<key>); trace_summary11(arr, ...) -> the
JSON `ksp11_summary` of one trial (gates, per-kind mean g / kappa / attention mass incl. random, m statistics, budget
frequency, candidate / transit-run counts, inserted-chunk statistics when prompt_inserted_chunks is known: a candidate is
"inserted" if its prompt chunk is).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

KIND_NAMES = ('grasp', 'release', 'transit_start', 'transit_end', 'first', 'last', 'random')   # = keyframes.KINDS[:-1]


def _row(x, b):
    a = np.asarray(x)
    return a[b] if a.ndim >= 1 and a.shape[0] > b else a


def summarize_trace11(t: Sequence[int], rows: Sequence[dict], b: int) -> Dict[str, np.ndarray]:
    """rows[c] = encoder.trace of policy call c (batched over envs) -> arrays of env b. Prompt-level entries (g, kind,
    chunk) are constant within a rollout and stored once (from the first call); per-call entries are stacked."""
    keep = [i for i, r in enumerate(rows) if r.get('ksp11_gates') is not None]
    t = np.asarray(t, np.int64)
    out: Dict[str, np.ndarray] = dict(t=np.asarray([t[i] for i in keep if i < len(t)], np.int32))
    rows = [rows[i] for i in keep]
    if not rows:
        return out
    r0 = rows[0]
    out['kind'] = np.asarray(r0['ksp11_kind'], np.int16)
    out['chunk'] = np.asarray(r0['ksp11_chunk'], np.int32)
    out['g'] = np.asarray(r0['ksp11_g'], np.float32)
    out['budget'] = np.asarray([bool(r0['ksp11_budget'])])
    out['n_transit'] = np.asarray([int(r0['ksp11_n_transit'])], np.int32)
    out['n_events'] = np.asarray([int(r0.get('ksp11_n_events', 0))], np.int32)
    out['gates'] = np.stack([np.asarray(r['ksp11_gates'], np.float32) for r in rows])          # (calls, 2)
    for key, dt in (('kappa', np.float32), ('m', np.float32), ('kappa_w', np.float32), ('m_w', np.float32),
                    ('m_hard', np.float32), ('H', np.float32), ('m_hard_w', np.float32), ('H_w', np.float32),
                    ('attn_kind', np.float32), ('valid', bool), ('valid_w', bool),
                    ('e', np.float32), ('e_valid', bool),           # v11.2 readout_offset: the end effector (B, 2)
                    ('servo_shift', np.float32), ('servo_phi', np.float32),     # v12 servo: (B, A) / (B, 22)
                    ('servo_active', np.int32), ('servo_closed', bool),         # v13 servo: (B,) / (B,)
                    ('servo_target', np.float32), ('servo_u', np.float32),      # v14 servo: (B, 3) / (B, 2)
                    ('servo_dist', np.float32), ('servo_dz', np.float32),       # (B,) / (B,)
                    ('servo_g', np.float32), ('servo_valid', bool),             # (B, n_out) / (B,)
                    ('where_delta', np.float32), ('where_valid', bool),         # v15 where_cond: (B, 2) m / (B,)
                    ('ee_frame_valid', bool), ('ee_frame_shift', np.float32),   # v17 ee_frame anchor: (B,) / (B, 2) m
                    ('anchor_X', np.float32), ('anchor_P', np.float32),         # (B, 3) / (B, 3)
                    ('anchor_kind', np.int16)):                                 # (B,)
        k = 'ksp11_' + key
        if all(r.get(k) is not None for r in rows):
            out[key] = np.stack([np.asarray(_row(r[k], b), dt) for r in rows])
    return out


def _finite_mean(values, nd: int = 5) -> Optional[float]:
    """Mean over the finite entries (None when there is none)."""
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    return round(float(v.mean()), nd) if v.size else None


def _mean_by_kind(values: np.ndarray, kinds: np.ndarray) -> Dict[str, Optional[float]]:
    """values (..., C) -> {kind: mean over the finite entries of the candidates of that kind (and the leading axes)}
    (None when the kind is absent or has no finite entry)."""
    out = {}
    for j, name in enumerate(KIND_NAMES):
        sel = kinds == j
        out[name] = _finite_mean(values[..., sel]) if sel.any() and values.size else None
    return out


def trace_summary11(arr: Dict[str, np.ndarray], *, inserted=None) -> dict:
    """JSON summary of one trial's slow-path trace (written under `ksp11_summary`)."""
    if 'gates' not in arr:
        return dict(calls=0)
    kinds = np.asarray(arr['kind'], np.int64)
    g = np.asarray(arr['g'], np.float64)
    out = dict(calls=int(len(arr['gates'])), n_candidates=int(len(kinds)), budget=bool(np.asarray(arr['budget'])[0]),
               n_transit=int(np.asarray(arr['n_transit'])[0]), n_events=int(np.asarray(arr['n_events'])[0]),
               gates_first=[round(float(x), 6) for x in arr['gates'][0]],
               gates_last=[round(float(x), 6) for x in arr['gates'][-1]],
               count_by_kind={name: int((kinds == j).sum()) for j, name in enumerate(KIND_NAMES)},
               g_by_kind=_mean_by_kind(g, kinds))
    if 'kappa' in arr:
        kap = np.asarray(arr['kappa'], np.float64)                         # (calls, C)
        out['kappa_by_kind'] = _mean_by_kind(kap, kinds)
        out['kappa_last_by_kind'] = _mean_by_kind(kap[-1:], kinds)
    if 'H' in arr:
        out['H_by_kind'] = _mean_by_kind(np.asarray(arr['H'], np.float64), kinds)
    if 'm' in arr:
        m = np.asarray(arr['m'], np.float64)                               # (calls, C, 2)
        ok = np.isfinite(m).all(-1).all(0)                                 # candidates with an m at every call
        mm = m[:, ok]
        out['m_mean'] = [round(float(x), 4) for x in mm.mean((0, 1))] if mm.size else None
        out['m_std_over_calls'] = round(float(mm.std(0).mean()), 5) if mm.size else None
        if len(m) > 1:
            out['m_step_median'] = (round(float(np.median(np.linalg.norm(np.diff(mm, axis=0), axis=-1))), 5)
                                    if mm.size else None)
    if 'm_hard' in arr:
        mh = np.asarray(arr['m_hard'], np.float64)
        okh = np.isfinite(mh).all(-1).all(0)
        if okh.any() and len(mh) > 1:                                      # how often the argmax patch moves
            out['m_hard_change_frac'] = round(float(np.mean(np.any(np.diff(mh[:, okh], axis=0) != 0, axis=-1))), 5)
    if 'kappa_w' in arr:
        out['kappa_wrist_mean'] = _finite_mean(arr['kappa_w']) if np.asarray(arr['kappa_w']).size else None
    if 'attn_kind' in arr:
        at = np.asarray(arr['attn_kind'], np.float64)                      # (calls, 7)
        out['attn_mass_by_kind'] = {name: round(float(at[:, j].mean()), 5) for j, name in enumerate(KIND_NAMES)}
    if 'servo_shift' in arr:                                               # v12 servo_residual (normalised actions)
        sh = np.asarray(arr['servo_shift'], np.float64)                    # (calls, A)
        out['servo_shift_rms'] = round(float(np.sqrt(np.mean(sh ** 2))), 6) if sh.size else None
        out['servo_shift_mean'] = [round(float(x), 6) for x in sh.mean(0)] if sh.size else None
    if 'servo_active' in arr:                                              # v13: how often the servo had a key state
        sa = np.asarray(arr['servo_active'], np.int64)
        out['servo_active_frac'] = round(float(np.mean(sa >= 0)), 5) if sa.size else None
    if 'servo_closed' in arr:                                              # v13: the gripper phase
        sc = np.asarray(arr['servo_closed'], bool)
        out['servo_closed_frac'] = round(float(np.mean(sc)), 5) if sc.size else None
    if 'servo_valid' in arr:                                               # v14: rows with a valid target point
        sv = np.asarray(arr['servo_valid'], bool)
        out['servo_valid_frac'] = round(float(np.mean(sv)), 5) if sv.size else None
    if 'servo_dist' in arr:                                                # v14: |d_xy| to the target (m)
        out['servo_dist_mean'] = _finite_mean(arr['servo_dist'])
    if 'where_valid' in arr:                                               # v15: rows with a valid where feature
        wv = np.asarray(arr['where_valid'], bool)
        out['where_valid_frac'] = round(float(np.mean(wv)), 5) if wv.size else None
    if 'where_delta' in arr:                                               # v15: |X - P_a|_xy the cond saw (m)
        wd = np.asarray(arr['where_delta'], np.float64)
        out['where_delta_mean'] = _finite_mean(np.linalg.norm(wd, axis=-1)) if wd.size else None
    if 'ee_frame_valid' in arr:                                            # v17: rows whose ee token was re-framed
        ev = np.asarray(arr['ee_frame_valid'], bool)
        out['ee_frame_valid_frac'] = round(float(np.mean(ev)), 5) if ev.size else None
    if 'ee_frame_shift' in arr:                                            # v17: |P_a - X_a|_xy applied (m)
        es = np.asarray(arr['ee_frame_shift'], np.float64)
        ok = np.asarray(arr['ee_frame_valid'], bool) if 'ee_frame_valid' in arr else np.ones(es.shape[:-1], bool)
        out['ee_frame_shift_mean'] = _finite_mean(np.linalg.norm(es, axis=-1)[ok]) if es.size else None
    if inserted is not None:
        ins = np.asarray(inserted, bool).reshape(-1)
        ch = np.asarray(arr['chunk'], np.int64)
        on = (ch >= 0) & (ch < len(ins))
        is_ins = np.zeros(len(ch), bool)
        is_ins[on] = ins[ch[on]]
        out['n_inserted_candidates'] = int(is_ins.sum())
        out['g_inserted'] = round(float(g[is_ins].mean()), 5) if is_ins.any() else None
        out['g_not_inserted'] = round(float(g[~is_ins].mean()), 5) if (~is_ins).any() else None
        if 'kappa' in arr and is_ins.any():
            out['kappa_inserted'] = _finite_mean(np.asarray(arr['kappa'])[:, is_ins])
    return out


V12_LOG_KEYS = ('l_gate', 'g_active_mean', 'g_inactive_mean', 'gate_active_frac', 'servo_W_norm', 'servo_shift_rms',
                'servo_phi_valid_frac')                  # v12 (brief M6) train-log columns without the ksp11_ prefix
V13_LOG_KEYS = ('l_servo', 'l_servo_zero', 'l_servo_const', 'servo_gain', 'servo_weight', 'servo13_W_norm',
                'servo_closed_frac', 'servo_closed_cmd_agree', 'servo_eps_rms')    # v13 (brief M7) train-log columns
SERVO_POINT_RULES = ('soft', 'hard', 'local3', 'local5', 'prior5', 'p2p')   # = keyframes.SERVO_POINT_RULES (numpy-only;
                                                                             # brief M15: + p2p)
V14_LOG_KEYS = ('servo14_W_norm', 'servo_theta_deg', 'servo_valid_frac', 'servo_dist_mean', 'servo_frac_far',
                'servo_cos_far', 'servo_cos_near', 'servo_ratio_far', 'servo_g_far', 'servo_g_near',
                'servo_kappa_mean',                       # v14 (brief M10) train-log columns (+ the v13 l_servo* ones)
                'servo_zc_event_frac',                    # brief M11: the valid rows whose plane height is the event's
                # brief M12 (servo_point): the far cosine each point rule would give, the configured rule's window mass,
                # the valid rows whose prior5 disc was non-empty (with the target, as servo_cos_far)
                *(f'servo_cos_far_{r}' for r in SERVO_POINT_RULES), 'servo_pt_mass_mean', 'servo_prior_frac')
# brief M12: the oracle diagnostics - only on log steps WITH the training label rows (absent otherwise, not None)
V14_ORACLE_LOG_KEYS = ('servo_cos_far_oracle', *(f'servo_pt_err_{r}' for r in SERVO_POINT_RULES),
                       'servo_wrong_mode_frac', 'servo_oracle_rows')
# brief M13 (v15): the V14_LOG_KEYS that need the gain head - absent under servo_shift off (every other v14 key stays)
V14_HEAD_LOG_KEYS = ('servo14_W_norm', 'servo_theta_deg', 'servo_cos_far', 'servo_cos_near', 'servo_ratio_far',
                     'servo_g_far', 'servo_g_near')
# where_cond on: on every log step; + with the training label rows; servo_dir delta: the rows without a relocation
V15_LOG_KEYS = ('where_W_norm', 'where_inj_rms', 'where_cond_rms', 'where_valid_frac', 'where_delta_mean',
                'where_delta_big_frac')
V15_ORACLE_LOG_KEYS = ('where_delta_err', 'where_oracle_rows')
V15_DELTA_LOG_KEYS = ('servo_delta_zero_frac',)
V15_TRACE_KEYS = ('ksp11_where_delta', 'ksp11_where_valid')        # where_cond on: (B, 2) m (NaN invalid) / (B,)
# brief M15 (v17) ee_frame anchor: on every training log step; + with the training label rows (the M12 / M13 oracle)
V17_LOG_KEYS = ('ee_frame_valid_frac', 'ee_frame_shift_mean', 'ee_frame_shift_big_frac')
V17_ORACLE_LOG_KEYS = ('ee_frame_anchor_err', 'ee_frame_oracle_rows')
# ee_frame anchor (eval and train log steps): (B,) bool / (B, 2) m the APPLIED shift_xy (0 on invalid rows and under the
# 'ee_frame' knockout, see ksp11_ee_frame_applied) / (B, 3) X_a and (B, 3) P_a (NaN on invalid rows / without an active
# key state) / (B,) the active candidate's kind index (keyframes.KINDS; -1 none) / () bool the edit was applied
V17_TRACE_KEYS = ('ksp11_ee_frame_valid', 'ksp11_ee_frame_shift', 'ksp11_anchor_X', 'ksp11_anchor_P', 'ksp11_anchor_kind',
                  'ksp11_ee_frame_applied')


def train_log_rows(records: Sequence[dict]) -> Dict[str, list]:
    """ksp11_* columns (+ the v12 V12_LOG_KEYS, the v13 V13_LOG_KEYS, the v14 V14_LOG_KEYS and V14_ORACLE_LOG_KEYS, the
    v15 V15_LOG_KEYS / V15_ORACLE_LOG_KEYS / V15_DELTA_LOG_KEYS) of a train log (ksp11_train_log.rank0.jsonl rows) ->
    {column: values} (figure 1 over training)."""
    keys = set(V12_LOG_KEYS + V13_LOG_KEYS + V14_LOG_KEYS + V14_ORACLE_LOG_KEYS + V15_LOG_KEYS + V15_ORACLE_LOG_KEYS
               + V15_DELTA_LOG_KEYS + V17_LOG_KEYS + V17_ORACLE_LOG_KEYS)
    cols: Dict[str, list] = {}
    for r in records:
        for k, v in r.items():
            if (str(k).startswith('ksp11_') or k in keys) and isinstance(v, (int, float)) and v is not None:
                cols.setdefault(k, []).append(float(v))
    return cols


__all__ = ['KIND_NAMES', 'V12_LOG_KEYS', 'V13_LOG_KEYS', 'V14_LOG_KEYS', 'SERVO_POINT_RULES', 'V14_ORACLE_LOG_KEYS',
           'V14_HEAD_LOG_KEYS', 'V15_LOG_KEYS', 'V15_ORACLE_LOG_KEYS', 'V15_DELTA_LOG_KEYS', 'V15_TRACE_KEYS',
           'V17_LOG_KEYS', 'V17_ORACLE_LOG_KEYS', 'V17_TRACE_KEYS',
           'summarize_trace11', 'trace_summary11', 'train_log_rows']
