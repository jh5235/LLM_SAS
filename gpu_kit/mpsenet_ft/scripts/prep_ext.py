"""Curate the external human-sound noise used for training (run inside the folder holding the downloads).

  ESC-50-master/          (github.com/karolpiczak/ESC-50, CC BY-NC 3.0)   -> curated/esc50     6 human classes x 40
  vocalsound/audio_16k/   (github.com/YuanGongND/vocalsound, CC BY-SA 4.0) -> curated/vocalsound 400 per class (seed 0)
  demand/{PCAFETER,PRESTO,OMEETING}/ch*.wav (zenodo 1227121, 16 kHz)     -> curated/demand     10-s chunks
"""
import glob, os, random
import pandas as pd
import soundfile as sf

os.makedirs("curated/esc50", exist_ok=True); os.makedirs("curated/vocalsound", exist_ok=True); os.makedirs("curated/demand", exist_ok=True)
m = pd.read_csv("ESC-50-master/meta/esc50.csv")
for f in m[m.category.isin(["snoring", "crying_baby", "coughing", "laughing", "breathing", "sneezing"])].filename:
    d = f"curated/esc50/{f}"
    if not os.path.exists(d):
        os.symlink(os.path.abspath(f"ESC-50-master/audio/{f}"), d)
random.seed(0)
by = {}
for f in sorted(glob.glob("vocalsound/audio_16k/*.wav")):
    by.setdefault(f.rsplit("_", 1)[1][:-4], []).append(f)
for v in by.values():
    for f in random.sample(v, min(400, len(v))):
        os.symlink(os.path.abspath(f), "curated/vocalsound/" + os.path.basename(f))
for f in sorted(glob.glob("demand/**/*.wav", recursive=True)):
    x, sr = sf.read(f)
    env, ch = f.split("/")[-2], os.path.basename(f)[:-4]
    for i in range(0, len(x) - 10 * sr + 1, 10 * sr):
        sf.write(f"curated/demand/{env}_{ch}_{i // sr:03d}.wav", x[i:i + 10 * sr], sr, subtype="PCM_16")
