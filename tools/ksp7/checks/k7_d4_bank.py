"""D4 (K7 Phase 1d; design/v7_4_decision_fable.md §3.1): how much of the v7.3 swap signal was CF-bank staleness.

Continue a v7.3 run from its epoch training state (raw weights + optimizer, LR = the cosine schedule at that step,
no EMA, prompt warp off) for --steps optimizer steps with the run's own compute_loss (so the per-task CF bank fills and
ages exactly as in training). Every --every steps, in eval mode / no grad, on the current batch with one fixed noise draw:
  L_true   (true prompt, compiled now),
  L_bank   (negative = the bank entry of a hard neighbour, compiled when it was banked, i.e. with older parameters),
  L_fresh  (the SAME negative task's raw prompt from that banking step, compiled now with the current parameters);
ratio_bank = L_bank / L_true - 1, ratio_fresh = L_fresh / L_true - 1, plus the entry's age in steps.
Run with K7_IMPL=<the run's frozen implementation (or the probe copy)>. Diagnostic only.
usage: k7_d4_bank.py --run RUN --state RUN/training_state/epoch_000002 --out OUT.json [--steps 300 --every 5 --gpu 0]"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k7_probes as P   # noqa: E402  (also applies K7_IMPL to sys.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--state', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--every', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bpp-root', type=Path, default=Path('/home/guanchenhao/BPP'))
    args = ap.parse_args()
    import torch
    import torch.nn.functional as F
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    env = P.build_ksp7(cfg, args.run)
    try:
        policy, info = P.load('ksp7', args.run / 'checkpoints' / 'latest.ckpt', args.bpp_root)
        sd = torch.load(args.state / 'pytorch_model.bin', map_location='cpu', weights_only=False)
        missing = policy.load_state_dict(sd, strict=True)
        policy.cuda()
        opt = policy.get_optimizer(**OmegaConf.to_container(cfg.optimizer, resolve=True))
        opt.load_state_dict(torch.load(args.state / 'optimizer.bin', map_location='cpu', weights_only=False))
        for st in opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    st[k] = v.cuda()
        step0 = int(policy.ksp_step.item())
        epochs = int(cfg.training.num_epochs)
        T_total = len(env['batched']) * epochs
        policy.ksp_total_train_steps = T_total
        warm = int(float(cfg.training.lr_warmup_proportion) * T_total)
        prog = (step0 - warm) / max(1, T_total - warm)
        lr = float(cfg.optimizer.lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g['lr'] = lr
        clip = float(cfg.training.clip_grad_norm)
        enc = policy.obs_encoder
        n_t = int(policy.noise_scheduler.config.num_train_timesteps)
        print(json.dumps(dict(step0=step0, T_total=T_total, lr=lr, clip=clip, hard_frac=policy.ksp7_train_cfg.get('hard_frac'),
                              n_hard_map=len(getattr(policy, '_hard_neg', {})))), flush=True)
        raw = {}                      # task -> (raw prompt on CPU, step banked)
        orig_cl = policy.compute_loss

        def compute_loss(batch):
            out = orig_cl(batch)
            tn = batch['metadata'].get('task_name')
            tn = tn[0] if isinstance(tn, (list, tuple)) else tn
            raw[str(tn)] = (P.to_dev(batch['obs']['prompt'], 'cpu'), int(policy.ksp_step.item()))
            return out
        plan = P.sample_plan(env, args.steps, args.seed)
        rng = np.random.default_rng(args.seed)
        rows = []
        for i, rec in enumerate(plan):
            batch, t, T, ep = P.query_batch(env, rec['task'], rec['choice'], rec['query_seed'])
            batch['obs']['prompt'] = P.prompt_item(env, rec['prompt_idx'])
            batch['ksp7_query'] = dict(t=torch.as_tensor(t), episode=torch.as_tensor(ep), T=torch.as_tensor(T))
            batch['metadata']['task_name'] = rec['task']
            batch = P.to_dev(batch, 'cuda')
            policy.train()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = compute_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if (i + 1) % args.every:
                continue
            # ---- measurement (eval, no grad)
            cand = [k for k in policy._hard_neg.get(rec['task'], []) if k in policy._cf_bank and k in raw and k != rec['task']]
            is_hard = bool(cand)
            if not cand:
                cand = [k for k in policy._cf_bank if k in raw and k != rec['task']]
            if not cand:
                continue
            neg = cand[int(rng.integers(len(cand)))]
            policy.eval()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                enc.progress = policy.ksp_progress()
                obs = dict(batch['obs'])
                prompt = obs.pop('prompt')
                comp = enc.compile_prompt(policy._prep_prompt(prompt))
                nact = policy.normalizer['action'].normalize(batch['action'])
                current = enc.encode_current(obs)
                dok = P.done_ok_for(policy, t, T)
                kw = {} if dok is None else dict(done_ok=dok)
                cond, aux = enc.read(None, comp, actions=nact, mode='train', current=current, **kw)
                comp_b = policy._bank_unpack(policy._cf_bank[neg])
                comp_f = enc.compile_prompt(policy._prep_prompt(P.to_dev(raw[neg][0], 'cuda')))
                cond_b, _ = enc.read(None, comp_b, actions=nact, mode='swap', current=current, scaffold_tokens=aux.get('scaf'), **kw)
                cond_f, _ = enc.read(None, comp_f, actions=nact, mode='swap', current=current, scaffold_tokens=aux.get('scaf'), **kw)
                noise, nn_, ts = P.fixed_noise(tuple(nact.shape), n_t, float(policy.input_pertub), 'cuda', args.seed * 100003 + i)
                noisy = policy.noise_scheduler.add_noise(nact, nn_, ts)

                def L(c):
                    pred = policy.model(noisy, ts, local_cond=None, global_cond=c)
                    return F.mse_loss(pred.float(), noise.float(), reduction='none').reshape(pred.shape[0], -1).mean(1)
                lt, lb, lf = L(cond), L(cond_b), L(cond_f)
            low = (ts < max(1, int(round(0.2 * n_t)))).cpu().numpy()
            ph = t / np.maximum(T, 1)
            r = dict(step=int(policy.ksp_step.item()), task=P.task_stem(rec['task']), neg=P.task_stem(neg), hard=is_hard,
                     age=int(policy.ksp_step.item()) - raw[neg][1],
                     L_true=float(lt.mean()), L_bank=float(lb.mean()), L_fresh=float(lf.mean()),
                     ratio_bank=float(lb.mean() / lt.mean() - 1), ratio_fresh=float(lf.mean() / lt.mean() - 1))
            m = (ph >= 0.4) & low
            if m.any():
                mm = torch.as_tensor(m, device=lt.device)
                r.update(ratio_bank_late_low=float(lb[mm].mean() / lt[mm].mean() - 1),
                         ratio_fresh_late_low=float(lf[mm].mean() / lt[mm].mean() - 1))
            rows.append(r)
            print(json.dumps(r), flush=True)
        rb = np.array([r['ratio_bank'] for r in rows]); rf = np.array([r['ratio_fresh'] for r in rows])
        age = np.array([r['age'] for r in rows])
        summ = dict(n=len(rows), hard_frac_measured=float(np.mean([r['hard'] for r in rows])) if rows else None,
                    ratio_bank_mean=float(rb.mean()), ratio_fresh_mean=float(rf.mean()),
                    bank_minus_fresh_mean=float((rb - rf).mean()), age_median=float(np.median(age)),
                    corr_age_vs_bank_minus_fresh=float(np.corrcoef(age, rb - rf)[0, 1]) if len(rows) > 2 else None,
                    step0=step0, lr=lr, warp='off', ema='none')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(summary=summ, rows=rows, load_info=info), indent=1, default=str))
        print('SUMMARY', json.dumps(summ), flush=True)
    finally:
        env['stack'].close()


if __name__ == '__main__':
    main()
