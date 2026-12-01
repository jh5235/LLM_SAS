import sys, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gpu_kit"))
import soundfile as sf
from shaping import shape
src, dst = Path(sys.argv[1]), Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
def one(f):
    x, sr = sf.read(f, dtype="float64")
    sf.write(dst / f.name, shape(x, use_gate=False), sr, subtype="FLOAT")
files = sorted(src.glob("*.wav"))
with ProcessPoolExecutor(20) as ex: list(ex.map(one, files, chunksize=64))
print("shaped", len(files))
