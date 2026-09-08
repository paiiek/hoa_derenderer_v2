"""Step 1: one forward pass of the patched DeepASA on random [1,4,64000] on GPU0.

Reports whether the Mamba2 triton kernels run on sm_75 in fp32, peak VRAM and wall
time. Writes runs/deepasa_smoke.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from deepasa_wrap import DeepASAWrapper, activity_mask  # noqa: E402


def main():
    out = {"device": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
           "torch": torch.__version__}
    t0 = time.time()
    w = DeepASAWrapper("cuda:0")
    out["load_s"] = round(time.time() - t0, 2)
    out["n_params"] = w.n_params
    torch.manual_seed(0)
    x = torch.randn(1, 4, 64000) * 0.1
    try:
        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize()
        t0 = time.time(); r = w.run(x); torch.cuda.synchronize()
        out["first_forward_s"] = round(time.time() - t0, 3)
        t0 = time.time()
        for _ in range(3):
            r = w.run(x)
        torch.cuda.synchronize()
        out["forward_s"] = round((time.time() - t0) / 3, 3)
        out["peak_vram_MiB"] = round(torch.cuda.max_memory_allocated(0) / 2 ** 20)
        out["peak_vram_reserved_MiB"] = round(torch.cuda.max_memory_reserved(0) / 2 ** 20)
        out["shapes"] = {k: list(v.shape) for k, v in r.items()}
        out["finite"] = {k: bool(torch.isfinite(v).all()) for k, v in r.items()}
        out["active_frames_per_slot"] = activity_mask(r["doa"], r["onoff"]).sum(-1).tolist()
        out["stem_rms"] = r["stems"][0].pow(2).mean(-1).sqrt().tolist()
        out["triton_mamba2"] = "ok"
    except Exception as e:  # noqa: BLE001
        out["triton_mamba2"] = "FAILED: " + repr(e)[:400]
        out["traceback"] = traceback.format_exc()[-3000:]
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(ROOT, "runs", "deepasa_smoke.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
