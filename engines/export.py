#!/usr/bin/env python3
"""A steer of this repository as a file for another engine. Needs numpy; safetensors only for that format.

  export.py list                                              the steers there are
  export.py NAME --to llama.cpp   [--strength 1] [--out DIR]  GGUF control vector, and the command that uses it
  export.py NAME --to safetensors [--strength 1] [--out DIR]  {"29": vector}: for engines/nano_hook.py (PyTorch)
  export.py NAME --to qengine     [--out DIR]                 the vector with its .json, for the original QEngine and QENano

NAME: a preset (cats, ocean, french, ...) or the path of a .gguf of this repository. The tested scale of a preset is multiplied into the file, so the
engine's own scale starts at 1. A preset with a detector ("auto") exists in QENano only: a constant push of the same vector is something else, so it is refused."""
import argparse, json, os, shutil, struct, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
HIDDEN, BLOCKS = 3072, 40


def read(path):
    """a control vector file (GGUF 3, F32) -> {block: vector}, only the blocks that hold something"""
    b = open(path, "rb").read()
    if b[:4] != b"GGUF":
        raise SystemExit(f"{path}: not a GGUF file")
    nt, nk = struct.unpack_from("<QQ", b, 8)
    at, align = 24, 32
    def text():
        nonlocal at
        n = struct.unpack_from("<Q", b, at)[0]; at += 8 + n
        return b[at - n:at].decode()
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def value(t):
        nonlocal at
        if t == 8:
            return text()
        if t == 9:
            t, n = struct.unpack_from("<IQ", b, at); at += 12
            return [value(t) for _ in range(n)]
        at += size[t]
        return b[at - size[t]:at]
    for _ in range(nk):
        k = text(); t = struct.unpack_from("<I", b, at)[0]; at += 4
        v = value(t)
        if k == "general.alignment":
            align = struct.unpack("<I", v)[0]
    ts = []
    for _ in range(nt):
        n = text(); d = struct.unpack_from("<I", b, at)[0]; at += 4
        shape = struct.unpack_from(f"<{d}Q", b, at); at += 8 * d
        kind, off = struct.unpack_from("<IQ", b, at); at += 12
        ts.append((n, shape, kind, off))
    base = (at + align - 1) // align * align
    out = {}
    for n, shape, kind, off in ts:
        if kind != 0 or shape != (HIDDEN,) or not n.startswith("direction."):
            raise SystemExit(f"{path}: {n} {shape} is not a Nano steering direction")
        v = np.frombuffer(b, "<f4", HIDDEN, base + off)
        if v.any():
            out[int(n.split(".")[1])] = v
    return out


def write_llamacpp(path, vecs):
    """direction.1 .. direction.39: llama.cpp refuses a direction.0, and its block numbers are those of these vectors"""
    if 0 in vecs:
        raise SystemExit("llama.cpp cannot steer block 0")
    s = lambda x: struct.pack("<Q", len(x)) + x.encode()
    names = range(1, BLOCKS)
    h = b"GGUF" + struct.pack("<IQQ", 3, len(names), 2) + s("general.architecture") + struct.pack("<I", 8) + s("controlvector") + s("controlvector.layer_count") + struct.pack("<II", 4, BLOCKS)
    for i, l in enumerate(names):
        h += s(f"direction.{l}") + struct.pack("<IQIQ", 1, HIDDEN, 0, i * HIDDEN * 4)
    h += b"\0" * (-len(h) % 32)
    with open(path, "wb") as f:
        f.write(h)
        for l in names:
            f.write(np.asarray(vecs.get(l, np.zeros(HIDDEN)), "<f4").tobytes())


def find(name):
    """-> (short name, path of the .gguf, scale, preset or None)"""
    P = json.load(open(ROOT + "/presets/presets.json"))
    if name in P:
        s = P[name]["steering"]
        return name, f"{ROOT}/presets/{s['vector']}.gguf", s.get("scale", 1), P[name]
    if name.endswith(".gguf") and os.path.isfile(name):
        return os.path.basename(name)[:-5], name, 1, None
    raise SystemExit(f'no steer "{name}"; there are: {", ".join(P)}, or the path of a .gguf')


def main():
    if sys.argv[1:] == ["list"]:
        for k, p in json.load(open(ROOT + "/presets/presets.json")).items():
            print(f"{k:<15} {'QENano only' if p['auto'] else 'every engine'}   {p['about']}")
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name"); ap.add_argument("--to", required=True, choices=["llama.cpp", "safetensors", "qengine"])
    ap.add_argument("--strength", type=float, default=1.0); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    name, path, scale, preset = find(a.name)
    if preset and preset["auto"]:
        raise SystemExit(f"{name} pushes only when its detector fires. Only QENano can do that; as a constant push it would act on every answer. Not exported")
    os.makedirs(a.out, exist_ok=True)
    if a.to == "qengine":
        for e in (".gguf", ".json"):
            shutil.copy(path[:-5] + e, a.out)
        v = os.path.basename(path)[:-5]
        return print(f'QE_STEER_DIR={os.path.abspath(a.out)} QE_STEER_DEFAULT=off ...the usual start of the server...\nin a request:  "steering": ' + json.dumps({"vector": v, "scale": scale * a.strength}))
    vecs = {k: v * np.float32(scale * a.strength) for k, v in read(path).items()}
    f = os.path.join(a.out, name + (".gguf" if a.to == "llama.cpp" else ".safetensors"))
    if a.to == "llama.cpp":
        write_llamacpp(f, vecs)
        print(f"{f}\nllama-server -m NANO.gguf --control-vector {f} --control-vector-layer-range {min(vecs)} {max(vecs)}\n(llama.cpp needs engines/llama.cpp/nemochonk-control-vector.patch: without it the vector is loaded and does nothing)")
    else:
        from safetensors.numpy import save_file
        save_file({str(k): np.ascontiguousarray(v) for k, v in vecs.items()}, f, {"model": "Mistral-5-Nano", "scale": str(scale * a.strength)})
        print(f"{f}\nused by engines/nano_hook.py")


if __name__ == "__main__":
    main()
