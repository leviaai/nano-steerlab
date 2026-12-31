"""steer.py without a server (needs the engine's folder: STEERLAB_ENGINE): the presets are whole, the choice is remembered, a steering made with steerlab can be added"""
import importlib.util, json, os, sys, tempfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.environ.get("STEERLAB_ENGINE") or os.path.dirname(os.path.dirname(R)); sys.path.insert(0, E + "/server")
os.environ["QENANO_URL"] = "http://127.0.0.1:9"
s = importlib.util.spec_from_file_location("steer", R + "/steer.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
from features.steering import check
t = tempfile.mkdtemp(); m.ROOT, m.OWN, m.CHOICE = t, t + "/run/steering", t + "/run/steering.json"
fs = sorted(f for f in os.listdir(m.SHIP) if f.endswith(".gguf")); info = {"default": None, "vectors": [{"name": f[:-5], "file": f"{m.SHIP}/{f}", "layers": [29, 29]} for f in fs]}
for k, p in m.presets().items():
    check(info, p["steering"])                               # as the server would judge it
    assert p["auto"] == ("when" in p["steering"]) and p["about"], k
m.choose("avoid-french", 0.5); assert m.now() == ("avoid-french", 0.5) and m.spec("avoid-french", 0.5)["scale"] == -2
for bad in (lambda: m.choose("nobody"), lambda: m.choose("cats", 9)):
    try: bad()
    except SystemExit: pass
    else: raise AssertionError("refused")
n = t + "/made"; os.makedirs(n + "/vectors")
for v in ("a_what", "a_when"): open(f"{n}/vectors/{v}.gguf", "w").close(); json.dump({}, open(f"{n}/vectors/{v}.floor.json", "w"))
json.dump({"name": "mine", "request": {"vector": "a_what", "when": "a_when", "scale": -3}}, open(n + "/result.json", "w"))
m.add(n); assert m.presets()["mine"]["auto"] and os.path.isfile(m.OWN + "/a_when.floor.json"); d = os.listdir(m.folder()); assert "a_when.gguf" in d and "presets.json" not in d and fs[0] in d
json.dump({"name": "ruled", "about": "off until x", "request": {"vector": "a_what", "when": {"vector": "b_when", "above": 0.6}, "scale": -4, "rewind": {"rule": "Say y."}}}, open(n + "/result.json", "w"))
for x in (".gguf", ".floor.json"): open(n + "/vectors/b_when" + x, "w").write("{}")
m.add(n); p = m.presets()["ruled"]; assert p["about"] == "off until x" and p["steering"]["rewind"]["rule"] == "Say y." and os.path.isfile(m.OWN + "/b_when.gguf")
m.main(["off"]); assert m.now()[0] == "off"
print("steer presets: ok")
