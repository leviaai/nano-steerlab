"""engines/export.py: a vector survives the way through a llama.cpp file; automatic steers are refused; every preset has its files"""
import importlib.util, json, os, subprocess, sys, tempfile
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = importlib.util.spec_from_file_location("export", R + "/engines/export.py"); X = importlib.util.module_from_spec(s); s.loader.exec_module(X)
P = json.load(open(R + "/presets/presets.json")); t = tempfile.mkdtemp()
for k, p in P.items():
    _, f, scale, _ = X.find(k); a = X.read(f); assert a and all(v.shape == (3072,) for v in a.values()), k
    r = subprocess.run([sys.executable, R + "/engines/export.py", k, "--to", "llama.cpp", "--strength", "0.5", "--out", t], capture_output=True, text=True)
    assert (r.returncode != 0) == p["auto"], (k, r.stderr)
    if not p["auto"]:
        b = X.read(f"{t}/{k}.gguf"); assert list(a) == list(b) == [29] and np.allclose(a[29] * scale * .5, b[29]) and b"direction.0\1" not in open(f"{t}/{k}.gguf", "rb").read(4096)
try: X.write_llamacpp(t + "/x.gguf", {0: np.ones(3072)})
except SystemExit: pass
else: raise AssertionError("block 0: refused")
print("export: ok")
