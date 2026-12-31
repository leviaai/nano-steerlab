#!/usr/bin/env python3
"""The steers for a running QENano: presets/presets.json, plus those added on this machine (run/steering/presets.json of the engine's folder).
steer.py list | set NAME [--strength 1.0] | off | pick | add FOLDER_OR_RESULT.json [NAME] | dir | apply | now | name
The choice goes to the running server (POST /v1/steering/default), counts for every request without a "steering" of its own, and is remembered for the next start.
Inside QENano this is `nanocode steer`. By hand: STEERLAB_ENGINE=/path/to/QENano-Turbo-3090 python steer.py list. For other engines: engines/README.md"""
import json, os, shutil, sys, urllib.error, urllib.request
HOME = os.path.dirname(os.path.realpath(__file__)); SHIP = HOME + "/presets"
ROOT = os.environ.get("STEERLAB_ENGINE") or (os.path.dirname(os.path.dirname(HOME)) if os.path.isfile(os.path.dirname(os.path.dirname(HOME)) + "/nanocode") else HOME + "/work"); OWN = ROOT + "/run/steering"; CHOICE = ROOT + "/run/steering.json"
URL = os.environ.get("QENANO_URL", "http://127.0.0.1:18081")
END = (".gguf", ".json", ".floor.json")


def load(p, default):
    try:
        with open(p) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def presets():
    return {**load(SHIP + "/presets.json", {}), **load(OWN + "/presets.json", {})}


def http(path, body=None):
    r = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=10))
    except urllib.error.HTTPError as e:
        try:
            m = json.loads(e.read())["error"]["message"]
        except (ValueError, KeyError, TypeError):
            m = str(e)
        sys.exit(m + ("\n(this server was started without the vectors: nanocode stop, then nanocode up)" if "unknown steering vector" in m or e.code == 404 else ""))
    except OSError:
        return None


def spec(name, strength):
    s = dict(presets()[name]["steering"])
    s["scale"] = round(s.get("scale", 1.0) * strength, 4)
    return s


def folder():
    """one folder with every vector, for the start of the server"""
    d = ROOT + "/run/steering-all"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for src in (SHIP, OWN):
        for f in sorted(os.listdir(src)) if os.path.isdir(src) else []:
            if f.endswith(END) and f != "presets.json":
                if os.path.lexists(f"{d}/{f}"):
                    os.remove(f"{d}/{f}")
                os.symlink(f"{src}/{f}", f"{d}/{f}")
    return d


def choose(name, strength=1.0, quiet=False):
    known = presets()
    if name != "off" and name not in known:
        sys.exit(f'no steering "{name}"; there are: off, {", ".join(known)}')
    if not 0 < strength <= 3:
        sys.exit("--strength goes from above 0 to 3; 1 is the tested strength")
    r = http("/v1/steering/default", {"steering": False if name == "off" else spec(name, strength), "name": name})
    os.makedirs(ROOT + "/run", exist_ok=True)
    with open(CHOICE, "w") as f:
        json.dump({"name": name, "strength": strength}, f)
    if quiet:
        return
    print("steering: " + (name if name == "off" else f"{name}, strength {strength:g}") + ("" if r is not None else "  (the engine is not running: it counts from the next start)"))
    if name != "off" and not known[name].get("auto"):
        print("note: this one is on in every answer and costs some quality. For real work use an auto one, or off")


def now():
    c = load(CHOICE, {"name": "off"})
    return c["name"] if c["name"] == "off" or c["name"] in presets() else "off", c.get("strength", 1.0)


def show(out=sys.stdout):
    n, s = now()
    for i, (k, about, auto) in enumerate([("off", "the plain model", None)] + [(k, v.get("about", ""), v.get("auto")) for k, v in presets().items()]):
        print(f" {'*' if k == n else ' '} {i}  {k:<18} {'' if auto is None else 'auto   ' if auto else 'always '}{about}" + (f"  (strength {s:g})" if k == n and s != 1 else ""), file=out)
    print("\n * = chosen now.  auto: off until the model turns to it by itself, then off again.  always: in every answer", file=out)


def pick():
    show(sys.stderr)
    print("number or name (Enter: no change): ", end="", file=sys.stderr, flush=True)
    a = sys.stdin.readline().strip()
    names = ["off", *presets()]
    if not a:
        return
    choose(names[int(a)] if a.isdigit() and int(a) < len(names) else a)


def add(path, name=None):
    """what `steerlab.py gate` made: its result.json, or the folder that holds it; or any folder with vectors and a presets.json"""
    p = os.path.abspath(path)
    r = p if p.endswith(".json") else p + ("/result.json" if os.path.isfile(p + "/result.json") else "/presets.json")
    d = load(r, None)
    if not isinstance(d, dict):
        sys.exit(f"{path}: no result.json or presets.json there")
    base = os.path.dirname(r)
    new = {name or d["name"]: {"auto": "when" in d["request"], "about": d.get("about", "made with steerlab gate"), "steering": d["request"]}} if "request" in d else d
    os.makedirs(OWN, exist_ok=True)
    for k, v in new.items():
        for vec in [v["steering"]["vector"]] + [w if isinstance(w, str) else w["vector"] for w in [v["steering"].get("when")] if w]:
            src = next((x for x in (base, base + "/vectors") if os.path.isfile(f"{x}/{vec}.gguf")), None)
            if not src:
                sys.exit(f"{k}: {vec}.gguf is not beside {r}")
            for e in END:
                if os.path.isfile(f"{src}/{vec}{e}"):
                    shutil.copy(f"{src}/{vec}{e}", OWN)
    o = load(OWN + "/presets.json", {})
    o.update(new)
    with open(OWN + "/presets.json", "w") as f:
        json.dump(o, f, indent=1)
    print("added: " + ", ".join(new) + ". The engine reads vectors at its start: nanocode stop, nanocode up, then nanocode steer " + next(iter(new)))


def main(a):
    c = a[0] if a else "list"
    if c == "list":
        show()
    elif c == "pick":
        pick()
    elif c == "dir":
        print(folder())
    elif c == "add":
        add(*a[1:3])
    elif c == "now":
        n, s = now()
        print(n if n == "off" else f"{n}, strength {s:g}" + (" (auto)" if presets()[n].get("auto") else " (always on)"))
    elif c == "name":                                      # short, for the model card of the agent
        n, s = now()
        print("" if n == "off" else n)
    elif c == "apply":
        n, s = now()
        choose(n, s, quiet=True)
    else:
        a = a[1:] if c == "set" else a
        s = 1.0
        if "--strength" in a:
            i = a.index("--strength")
            try:
                s = float(a[i + 1])
            except (IndexError, ValueError):
                sys.exit("--strength needs a number")
            a = a[:i] + a[i + 2:]
        choose(a[0], s)


if __name__ == "__main__":
    main(sys.argv[1:])
