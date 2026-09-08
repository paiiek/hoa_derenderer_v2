import json, os, numpy as np, soundfile as sf
from diag import ROOT, SR
base = os.path.join(ROOT, "EXPEDITION/PRE-PROCESSED"); D = {int(k): v for k, v in json.load(open("dip.json")).items()}
for sid in (9, 2, 4, 7, 1):
    S = D[sid]["dip_start"]
    with sf.SoundFile(os.path.join(base, "hoa", f"{sid}.wav")) as f:
        f.seek(S - 8192); x = f.read(1024 * 17, dtype='float32', always_2d=True)   # 8 blocks before, dip, 8 after; all 36 ch
    blocks = x.reshape(17, 1024, 36)
    rms = 20 * np.log10(np.sqrt((blocks ** 2).mean(1)) + 1e-12)   # (17, 36)
    dip = rms[8]; nb = np.median(np.delete(rms, 8, 0), 0)
    depth = dip - nb
    print(f"scene {sid}: dip depth per channel (dB, ch0..35): min {depth.min():.0f} max {depth.max():.0f}; "
          f"channels with depth < -20 dB: {int((depth < -20).sum())}/36; W {depth[0]:.0f} X {depth[1]:.0f} Y {depth[2]:.0f} Z {depth[3]:.0f}")
