#!/usr/bin/env python3
"""Train Landsat-LeJEPA (distributed data parallel, one process per GPU).

torchrun --nproc_per_node=4 scripts/train.py --run main --hdf5-dir <patches> --patch-parquet <patch table> \
    --eligibility configs/eligibility.npz --batch-size 32 --max-steps 200000 --grad-ckpt          # constant learning rate
torchrun --nproc_per_node=4 scripts/train.py --run cooldown --branch-from runs/main/resume_step200000.pt \
    --cooldown-steps 40000 ...                                                                   # linear decrease to zero
Schedule: linear warm-up (500 steps), constant learning rate, then a linear decrease to zero over --cooldown-steps
(either in one run with --cooldown-steps N, or as a second run that starts from an optimizer bundle of the first).
Global batch 128 = 4 GPUs x 32. All other settings are fixed in landsat_lejepa/recipe.py.
"""
import argparse, hashlib, json, os, random, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from landsat_lejepa import (LandsatLeJEPA, SIGReg, SequencePairDataset, EraBatchSampler, collate, total_loss,  # noqa: E402
                            interval_mask, subset_frames, recipe as R)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--hdf5-dir", required=True); ap.add_argument("--patch-parquet", required=True)
    ap.add_argument("--eligibility", required=True)
    ap.add_argument("--band-stats", default=str(ROOT / "configs/band_stats.json"))
    ap.add_argument("--dt-stats", default=str(ROOT / "configs/dt_stats.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs"))
    ap.add_argument("--batch-size", type=int, default=32, help="per GPU (the published model: 32 x 4 GPUs)")
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--cooldown-steps", type=int, default=0, help="final linear decrease to zero (0 = constant to the end)")
    ap.add_argument("--grad-ckpt", action="store_true"); ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=200); ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--opt-ckpt-every", type=int, default=5000, help="also keep an optimizer bundle resume_stepN.pt every N steps (0 = only resume_latest)")
    ap.add_argument("--resume", default=None, help="continue a run from an optimizer bundle (same schedule)")
    ap.add_argument("--branch-from", default=None, help="start the cooldown from an optimizer bundle of a constant-rate run: lr goes linearly to 0 over --cooldown-steps")
    args = ap.parse_args()
    assert args.opt_ckpt_every == 0 or args.opt_ckpt_every % args.save_every == 0

    rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl"); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    seed_all(R.SEED + rank)
    device = "cuda"; is0 = rank == 0
    dt = json.load(open(args.dt_stats))
    net = LandsatLeJEPA(dt_mean=dt["dt_mean"], dt_std=dt["dt_std"], grad_ckpt=args.grad_ckpt).to(device)
    model = DDP(net, device_ids=[int(os.environ["LOCAL_RANK"])]) if world > 1 else net
    sigreg = SIGReg(knots=R.SIG_KNOTS, num_proj=R.SIG_PROJ).to(device)
    sig_scale = R.SIG_REF_BATCH / float(args.batch_size * world)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=R.LR, weight_decay=R.WEIGHT_DECAY)
    ds = SequencePairDataset(args.hdf5_dir, args.patch_parquet, args.eligibility, args.band_stats,
                             dt_mean=dt["dt_mean"], dt_std=dt["dt_std"])
    sampler = EraBatchSampler(len(ds), args.batch_size, rank=rank, world=world, seed=R.SEED)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=args.num_workers, collate_fn=collate, pin_memory=True, persistent_workers=True)
    T = R.T

    def lr_at(s):
        if s < R.WARMUP_STEPS:
            return R.LR * s / max(1, R.WARMUP_STEPS)
        cd0 = args.max_steps - args.cooldown_steps
        return R.LR if (args.cooldown_steps <= 0 or s < cd0) else R.LR * max(0.0, args.max_steps - s) / max(1, args.cooldown_steps)

    out_dir = Path(args.out_dir) / args.run
    cfg = vars(args) | net.config() | {k: getattr(R, k) for k in dir(R) if k.isupper()} | {
        "world": world, "global_batch": args.batch_size * world, "start": str(datetime.now()),
        "band_idx": [0, 1, 2, 3, 4, 5], "band_mean": ds.band_mean.tolist(), "band_std": ds.band_std.tolist(),
        "band_stats_sha256": sha256(args.band_stats), "valid_qa": list(ds.valid_qa),
        "sig_scale": sig_scale, "eligible_per_era": ds.n_eligible,
        "loss": "(1-lambda)*mean(intra, cross, map, const) + lambda*mean(SIGReg(c), SIGReg(map))"}
    step, epoch = 0, 0
    src = args.branch_from or args.resume
    if src:
        rsd = torch.load(src, map_location="cpu", weights_only=False)
        assert "opt" in rsd, f"{src}: no optimizer state (use a resume_*.pt bundle)"
        net.load_state_dict(rsd["model"]); opt.load_state_dict(rsd["opt"])
        step = int(rsd["step"]); epoch = int(rsd.get("epoch", 0))
        rc = rsd["config"]
        assert np.allclose(rc["band_mean"], ds.band_mean) and abs(rc["dt_mean"] - dt["dt_mean"]) < 1e-12, "resume: input constants differ"
        assert rc.get("package_version") == net.config()["package_version"], "resume: checkpoint from another package version"
        if args.branch_from:
            assert args.cooldown_steps > 0, "--branch-from needs --cooldown-steps > 0"
            args.max_steps = step + args.cooldown_steps
            cfg["max_steps"] = args.max_steps; cfg["branch_from"] = str(src)
        ds.rng_salt = step
        sampler.set_epoch(epoch)
    if is0:
        out_dir.mkdir(parents=True, exist_ok=True)
        json.dump(cfg, open(out_dir / "config.json", "w"), indent=1, default=str)
        print(f"[model] {sum(p.numel() for p in net.parameters())/1e6:.1f}M params | data {len(ds):,} patches | eligible per era {ds.n_eligible} | "
              f"global batch {args.batch_size * world} | p_single {sampler.p_single:.4f} | sig_scale {sig_scale:.4f}"
              + (f" | resumed at step {step}" if src else ""), flush=True)
    bn_buf = [b for n, b in net.named_buffers() if "running_" in n or "num_batches_tracked" in n]

    def save(step):
        bad = [n for n, t in net.named_parameters() if not torch.isfinite(t).all()]
        if bad:
            raise RuntimeError(f"non-finite parameters, checkpoint not written: {bad[:5]}")
        sd = {"model": net.state_dict(), "config": cfg, "step": step}
        torch.save(sd, out_dir / f"ckpt_step{step:06d}.pt")
        sd["opt"] = opt.state_dict(); sd["epoch"] = epoch
        tmp = out_dir / "resume_latest.pt.tmp"; torch.save(sd, tmp); os.replace(tmp, out_dir / "resume_latest.pt")
        if args.opt_ckpt_every > 0 and step % args.opt_ckpt_every == 0:
            torch.save(sd, out_dir / f"resume_step{step:06d}.pt")

    model.train(); it = iter(dl); t0 = time.time(); n_nonfinite = 0
    while step < args.max_steps:
        bn_snap = [b.detach().clone() for b in bn_buf]
        try:
            b = next(it)
        except StopIteration:
            epoch += 1; sampler.set_epoch(epoch); it = iter(dl); b = next(it)
        px = b["pixels"].to(device, non_blocking=True)
        act = torch.nan_to_num(b["action"], 0.0).to(device)
        phase = b["phase"].to(device); crop = b["crop"].to(device)
        Tb = px.shape[2]
        if Tb == T:                                               # sequence-length augmentation (two-sensor eras)
            gk = np.random.default_rng([R.SEED, 7919, step])
            Kc = int(gk.integers(R.VAR_K_MIN, T)) if gk.random() < R.VAR_K_PROB else T
            if Kc < T:
                gsub = torch.Generator(device=px.device).manual_seed(R.SEED * 1000003 + step * 31 + rank)
                px, act, phase = subset_frames(px, phase, Kc, dt["dt_mean"], dt["dt_std"], gsub)
        giv = torch.Generator(device=px.device).manual_seed(R.SEED * 1000003 + step * 41 + rank * 11 + 3)
        keep = interval_mask(phase, R.SUBPERIOD_PFULL, R.SUBPERIOD_MIN, giv)   # sub-period augmentation
        for gp in opt.param_groups:
            gp["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(px, act, phase, crop, keep)
            loss, terms = total_loss(out, sigreg, step, R.LAMBDA, sync=world > 1, sig_scale=sig_scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, R.GRAD_CLIP)
        if not torch.isfinite(gnorm):
            n_nonfinite += 1; opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for b_, s_ in zip(bn_buf, bn_snap):
                    b_.copy_(s_)
            if is0:
                print(f"[warn] non-finite grad norm at step {step} (count {n_nonfinite}); step skipped", flush=True)
            if n_nonfinite > 20:
                raise RuntimeError("too many non-finite gradient steps")
            step += 1
            if is0 and (step % args.save_every == 0 or step == args.max_steps):
                save(step)
            continue
        opt.step(); step += 1
        if is0 and (step % args.log_every == 0 or step == 1):
            print(f"step {step}/{args.max_steps} | intra {out['intra'].item():.4f} cross {out['cross'].item():.4f} "
                  f"map {out['map'].item():.4f} const {out['const'].item():.4f} | sig_z {terms['sig_z'].item():.3f} "
                  f"sig_map {terms['sig_map'].item():.3f} | L_pred {terms['L_pred'].item():.4f} L_sig {terms['L_sig'].item():.3f} "
                  f"loss {loss.item():.4f} | gnorm {float(gnorm):.3f} cross_valid {out['cross_valid_frac'].item():.2f} "
                  f"const_valid {out['const_valid_frac'].item():.2f} overlap {out['overlap'].item():.2f} | era {int(b['era'][0])} K {px.shape[2]} "
                  f"keep {keep.sum(-1).float().mean().item():.1f} | lr {lr_at(step):.2e} | {step/(time.time()-t0):.2f} it/s", flush=True)
        if is0 and (step % args.save_every == 0 or step == args.max_steps):
            save(step)
    if world > 1:
        dist.destroy_process_group()
    if is0:
        print(f"[done] {datetime.now():%Y-%m-%d %H:%M:%S}", flush=True)


if __name__ == "__main__":
    main()
