#!/usr/bin/env python3
"""Train the set-prediction de-renderer on on-the-fly speech scenes.

Resumable: `--out DIR` holds last.pt (model+opt+step) and is resumed automatically
if present, so a killed session loses at most `--ckpt-every` steps. Val is a fixed
seed range on the packed validation split, scored every `--val-every` steps into
DIR/log.jsonl (one line per event -- the training curve is that file).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from v2model.setnet import SetDerenderer, set_loss  # noqa: E402
from render.scenes import PrerenderedDataset, SpeechSceneDataset, stems_from_spec  # noqa: E402

CFGS = {
    # name: model kwargs
    "A": dict(n_fft=512, hop=256, emb_dim=48, lstm_hidden=128, n_layers=4),
    "B": dict(n_fft=256, hop=128, emb_dim=48, lstm_hidden=128, n_layers=4),
    "S": dict(n_fft=256, hop=128, emb_dim=32, lstm_hidden=96, n_layers=3),
    "A2": dict(n_fft=512, hop=256, emb_dim=48, lstm_hidden=128, n_layers=2),   # ablation B: half the blocks
}


def collate(items):
    out = {k: torch.stack([it[k] for it in items]) for k in ("mixture", "dry", "az", "el", "valid")}
    out["k"] = torch.tensor([it["k"] for it in items])
    out["drr"] = torch.tensor([it["drr"] for it in items])
    return out


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    agg = {"si_sdr": [], "ang_deg": [], "k_acc": [], "exist_bce": [], "qdiv_db": []}
    for b in loader:
        x = b["mixture"].to(device)
        out = model(x)
        _, st = set_loss(out, b["dry"].to(device), b["az"].to(device), b["el"].to(device),
                         b["valid"].to(device))
        for k in agg:
            agg[k].append(st[k])
    model.train()
    return {k: float(np.nanmean(v)) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="A", choices=list(CFGS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-split", default="train100,dml_train")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "train_render"),
                    help="prerendered shards; pass '' to render on the fly")
    ap.add_argument("--val-split", default="validation_packed")
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--n-queries", type=int, default=6)
    ap.add_argument("--w-ang", type=float, default=2.0)
    ap.add_argument("--w-exist", type=float, default=1.0,
                    help="existence-BCE weight in set_loss (A count-head lever, docs/A_count_prereg.md)")
    ap.add_argument("--cost", default="full", choices=["full", "pit", "fixed"],
                    help="matching in set_loss: full (Hungarian, DETR cost), pit (Hungarian, "
                         "stem-only cost), fixed (no matching, energy-ordered slots)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=None,
                    help="cap the prerendered set to its first N scenes (ablation B: half data)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    device = "cuda"
    torch.manual_seed(a.seed)
    model = SetDerenderer(n_queries=a.n_queries, **CFGS[a.cfg]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps,
                                                pct_start=0.02, anneal_strategy="cos",
                                                div_factor=20, final_div_factor=50)
    step = 0
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    json.dump({**vars(a), "model": CFGS[a.cfg]}, open(os.path.join(a.out, "config.json"), "w"), indent=1)

    ks = tuple(range(1, a.kmax + 1))
    # train seeds: one seed per (step, batch element), never reused across a resume
    if a.data_dir:
        train_ds = PrerenderedDataset(a.data_dir, n=a.n_train)   # epochs over a fixed rendered set
        print(f"prerendered: {len(train_ds)} scenes", flush=True)
    else:
        train_ds = SpeechSceneDataset(a.steps * a.batch * a.accum, stems_from_spec(a.train_split), k=ks,
                                      seed0=1_000_000 * (a.seed + 1))
    val_ds = SpeechSceneDataset(a.n_val, stems_from_spec(a.val_split), k=ks, seed0=10_000)
    val_loader = DataLoader(val_ds, batch_size=a.batch, num_workers=a.workers, collate_fn=collate)

    need = (a.steps - step) * a.batch * a.accum
    start = step * a.batch * a.accum
    # sequential over the (shuffled-at-render-time) set, wrapping into epochs; a resume
    # continues from the item it stopped at
    sampler = [(start + j) % len(train_ds) for j in range(need)]
    loader = DataLoader(torch.utils.data.Subset(train_ds, sampler), batch_size=a.batch,
                        num_workers=a.workers, collate_fn=collate, drop_last=True,
                        persistent_workers=True, prefetch_factor=4)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def save(tag="last"):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step, "cfg": CFGS[a.cfg],
                    "n_queries": a.n_queries}, os.path.join(a.out, f"{tag}.pt.tmp"))
        os.replace(os.path.join(a.out, f"{tag}.pt.tmp"), os.path.join(a.out, f"{tag}.pt"))

    model.train()
    t0 = time.time()
    run = {"loss": [], "si_sdr": [], "ang_deg": [], "k_acc": [], "qdiv_db": []}
    best = -1e9
    for b in loader:
        x = b["mixture"].to(device, non_blocking=True)
        out = model(x)
        loss, st = set_loss(out, b["dry"].to(device), b["az"].to(device), b["el"].to(device),
                            b["valid"].to(device), w_ang=a.w_ang, w_exist=a.w_exist, cost_kind=a.cost)
        (loss / a.accum).backward()
        micro = getattr(main, "micro", 0) + 1; main.micro = micro
        if micro % a.accum != 0:
            continue
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        run["loss"].append(loss.item()); run["si_sdr"].append(st["si_sdr"])
        run["ang_deg"].append(st["ang_deg"]); run["k_acc"].append(st["k_acc"]); run["qdiv_db"].append(st["qdiv_db"])
        if step % 50 == 0:
            rec = {"ev": "train", "step": step, "lr": sched.get_last_lr()[0],
                   "s_per_step": (time.time() - t0) / 50, "grad_norm": float(gn),
                   **{k: float(np.nanmean(v)) for k, v in run.items()}}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            run = {k: [] for k in run}; t0 = time.time()
        if step % a.ckpt_every == 0:
            save("last")
        if step % a.val_every == 0 or step == a.steps:
            v = evaluate(model, val_loader, device)
            rec = {"ev": "val", "step": step, **v}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if v["si_sdr"] > best:
                best = v["si_sdr"]; save("best")
            t0 = time.time()
        if step >= a.steps:
            break
    save("last")
    print("DONE", step, flush=True)


if __name__ == "__main__":
    main()
