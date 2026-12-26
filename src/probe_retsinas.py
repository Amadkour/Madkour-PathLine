"""Rendered misspelling pairs (D76) through Retsinas' released model (D98).
python -I probe_retsinas.py <project root> <pairs.npz> <pairs.json> <out dir>"""
import sys, os, json, types, importlib.util
root = sys.argv[1]
sys.path.insert(0, root + "/src")
import numpy as np, torch, editdistance
from skimage.transform import resize
import sota_retsinas as R
torch.set_num_threads(4)
repo = root + "/external/retsinas/repo"
R.use_repo(repo)
spec = importlib.util.spec_from_file_location("retsinas_models", f"{repo}/models.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
arch = types.SimpleNamespace(cnn_cfg=[[2, 64], "M", [3, 128], "M", [2, 256]], head_type="both",
                             rnn_type="lstm", rnn_layers=3, rnn_hidden_size=256, flattening="maxpool", stn=False)
classes = [str(c) for c in np.load(f"{repo}/saved_models/classes.npy", allow_pickle=False)]
net = mod.HTRNet(arch, len(classes) + 1)
net.load_state_dict(torch.load(f"{repo}/saved_models/htrnet.pt", map_location="cpu", weights_only=True), strict=True)
net.eval()
def read(a, height):
    img = a.astype(np.float32) / 255.0                      # ours: ink already high
    if height != img.shape[0]:
        img = resize(image=img, output_shape=(height, max(8, round(img.shape[1] * height / img.shape[0]))))
    x = torch.from_numpy(R.their_preprocess(img)).float()[None, None]
    with torch.no_grad():
        ids = net(x)[0].argmax(2)[:, 0].tolist()
    tt = [v for j, v in enumerate(ids) if j == 0 or v != ids[j - 1]]
    return "".join(classes[t - 1] for t in tt if t != 0).strip()
z = np.load(sys.argv[2]); meta = json.load(open(sys.argv[3], encoding="utf-8"))
norm = lambda s: " ".join(s.split())
cer = lambda hs, rs: 100 * sum(editdistance.eval(r, h) for r, h in zip(rs, hs)) / sum(map(len, rs))
for height in (56, 64):
    hc = [read(z[f"c{i}"], height) for i in range(len(meta))]
    hb = [read(z[f"b{i}"], height) for i in range(len(meta))]
    fate = {"faithful": 0, "corrected": 0, "other": 0}
    for p, h in zip(meta, hb):
        hw = h.split(" ")
        for i in p["idx"]:
            w, c = p["bad"].split(" ")[i], p["clean"].split(" ")[i]
            fate["faithful" if w in hw else "corrected" if c in hw else "other"] += 1
    n = sum(fate.values())
    res = dict(system="retsinas", height=height, lines=len(meta), misspelled_words=n,
               cer_clean=cer(hc, [p["clean"] for p in meta]), cer_misspelled=cer(hb, [p["bad"] for p in meta]),
               **{f"{k}_pct": 100 * v / n for k, v in fate.items()})
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in res.items()}), flush=True)
    if height == 56:
        os.makedirs(sys.argv[4], exist_ok=True)
        json.dump(res, open(sys.argv[4] + "/probe_rendered.json", "w"), indent=1)
        with open(sys.argv[4] + "/probe_rendered.tsv", "w", encoding="utf-8") as f:
            for p, c, b in zip(meta, hc, hb):
                f.write(f"{p['clean']}\t{c}\t{p['bad']}\t{b}\n")
