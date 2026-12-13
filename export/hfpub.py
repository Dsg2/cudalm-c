# hfpub: stage a cudalm checkpoint (+ optional transformers export) and its filled-in model card for the Hugging Face Hub.
#   python export/hfpub.py <model> <user/repo> --recipe <recipe.json> [--name N] [--hf fp32|bf16|q8] [--check CPU_EXE]
#                          [--ext] [--no-opt] [--rebench] [--rerun] [--push] [--private]
# Without --push it only writes <cudalm>/hfpub/<repo name>/ (checkpoint links, README.md) for review.
# Card = export/hfpub/card.md with {{key}} slots; recipe JSON holds the hand-written parts (title, intro, images,
# datasets, stages, examples) and may "include" a shared recipe. Scores of earlier models: export/hfpub/scores.json (local, created by --push).
import argparse, difflib, glob, hashlib, json, math, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); HP = os.path.join(HERE, "hfpub")
CORE = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "lambada", "arithmark"]
EXT = ["sciq", "openbookqa", "commonsense_qa", "siqa", "swag", "blimp"]
HEAD = {"hellaswag": "HellaSwag", "arc_easy": "ARC-E", "arc_challenge": "ARC-C", "piqa": "PIQA", "lambada": "LAMBADA",
        "arithmark": "ArithMark", "sciq": "SciQ", "openbookqa": "OpenBookQA", "commonsense_qa": "CSQA", "siqa": "SIQA",
        "swag": "SWAG", "blimp": "BLiMP"}
DESC = {".bin": "Model weights", ".bin.env": "Training config", ".bin.opt": "Adam state", ".bin.opt.mu": "Muon momentum",
        ".bin.opt.ng": "n-gram table optimizer state", ".bin.opt.t1": "Attention gate / sidecar state",
        ".bin.opt.x1": "Shared expert / canon state", ".bin.opt.fe": "Factorized embedding state", ".bin.opt.q": "QLM state"}

def load_recipe(p):
    r = json.load(open(p, encoding="utf-8"))
    if "include" in r:
        base = load_recipe(os.path.join(os.path.dirname(p), r.pop("include"))); base.update(r); r = base
    return r

def run(cmd, env=None):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, **(env or {})))
    if p.returncode: sys.exit(f"failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p.stdout

def mb(n): return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} kB" if n >= 1e3 else f"{n} B"
def mfmt(v): return f"{v:.2f}M" if v < 100 else f"{v:.1f}M"
def btok(t): return f"{t / 1e9:.3f}B" if isinstance(t, (int, float)) else str(t)

def info(exe, model):
    out = run([exe, "info", model]); i = {}
    m = re.search(r"D=(\d+) L=(\d+) H=(\d+) KV=(\d+) F=(\d+) T=(\d+) V=(\d+) experts=(\d+) win=(\d+)", out)
    if not m: sys.exit("cannot parse `cudalm info`:\n" + out)
    i.update(zip("D L H KV F T V E win".split(), map(int, m.groups())))
    i["env"] = dict(re.findall(r"^\s+(CUDALM_\w+)=(.*)$", out, re.M))
    i["params"] = {k.strip(): int(v.replace(",", "")) for k, v in re.findall(r"^  (\w[\w /]*?)\s+[\d.]+M\s+([\d,]+)", out, re.M)}
    return i

def lmeval(exe, model, tasks, cache, again):
    if again or not os.path.exists(cache):
        open(cache, "w", encoding="utf-8").write(run([exe, "lmeval", model, tasks]))
    txt = open(cache, encoding="utf-8").read(); s = {}
    for t in CORE + EXT:   # last summary line per task: acc_norm for MC (blimp: acc), acc for lambada
        ls = re.findall(rf"^  {t}\s+\d+\s+acc\s.*$", txt, re.M)
        if not ls: continue
        a, n = re.search(r"acc\s+([\d.]+)%", ls[-1]), re.search(r"acc_norm\s+([\d.]+)%", ls[-1])
        s[t] = float((a if t in ("lambada", "blimp") or not n else n).group(1))
    m = re.search(r"intelligence index ([\d.]+)", txt); s["ii"] = float(m.group(1)) if m else float("nan")
    return s

def table(cols, rows, bold=True):
    keys = [k for k, _ in cols]; best = {}
    if bold and len(rows) > 1:
        for k in keys[1:]:
            v = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and not math.isnan(r[k])]
            if v: best[k] = max(v)
    def cell(r, k):
        v = r.get(k, "")
        if not isinstance(v, (int, float)): return str(v)
        t = f"{v:.3f}" if k == "density" else f"{v:.2f}"
        return f"**{t}**" if best.get(k) == v else t
    return "\n".join(["| " + " | ".join(h for _, h in cols) + " |", "|" + " --- |" * len(cols)]
                     + ["| " + " | ".join(cell(r, k) for k in keys) + " |" for r in rows])

def examples(exe, model, rec, cache, again):
    if not again and os.path.exists(cache): return open(cache, encoding="utf-8").read()
    n, blocks = rec.get("example_tokens", 120), []
    for e in rec.get("examples", []):
        out = run([exe, "run", model, e["prompt"], str(n), str(e["temp"]), str(e.get("topk", 40))])
        txt = out.split("-" * 60)[1].strip("\n") if out.count("-" * 60) >= 2 else out.strip()
        m = re.search(r"\[cudalm\] (\d+) tok", out)
        if m and int(m.group(1)) >= n: txt += f" (truncated at {n} tokens)"
        blocks.append(f"Temp {e['temp']}\n```\n{txt}\n```")
    s = "\n\n".join(blocks); open(cache, "w", encoding="utf-8").write(s); return s

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def plan(repo, st, prune, work):
    """compare the staged folder with the live repo: what a push would add, change, keep and (with --prune) delete"""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFile
    try: remote = {f.path: f for f in HfApi().list_repo_tree(repo, recursive=True) if isinstance(f, RepoFile)}
    except Exception as e: print(f"[hfpub] {repo} not readable ({type(e).__name__}): push would create it"); remote = {}
    local = {os.path.relpath(os.path.join(d, f), st).replace(os.sep, "/"): os.path.join(d, f) for d, _, fs in os.walk(st) for f in fs}
    rows, up, gone, notes = [], 0, [], {}
    lfs = {f.lfs.sha256: k for k, f in remote.items() if f.lfs}   # the Hub stores LFS blobs once: same data = no transfer
    for k in sorted(set(local) | set(remote)):
        p, rf = local.get(k), remote.get(k)
        if p and not rf:
            act = "NEW"
            if os.path.getsize(p) > 1e6 and lfs.get(sha256(p)): act = "RENAMED"; notes[k] = f"  <- same data as {lfs[sha256(p)]}"
        elif p:
            sz = os.path.getsize(p)
            if rf.lfs: act = "same" if sz == rf.size and sha256(p) == rf.lfs.sha256 else "CHANGED"
            else:
                d = open(p, "rb").read(); act = "same" if hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest() == rf.blob_id else "CHANGED"
        elif k == ".gitattributes": act = "keep"
        else: act = "DELETE" if prune else "keep (remote only)"
        if act in ("NEW", "CHANGED"): up += os.path.getsize(p)
        if act == "DELETE": gone.append(k)
        rows.append((act, k, os.path.getsize(p) if p else rf.size))
    w = max(len(k) for _, k, _ in rows)
    print(f"\n[hfpub] push plan for https://huggingface.co/{repo}\n")
    for act, k, sz in rows: print(f"  {act:<18} {k:<{w}}  {mb(sz):>9}{notes.get(k, '')}")
    n = lambda t: sum(1 for x in rows if x[0] == t)
    print(f"\n  {n('NEW')} new, {n('RENAMED')} renamed (no transfer), {n('CHANGED')} changed, {n('same')} unchanged (skipped), {len(gone)} deleted, "
          f"{n('keep (remote only)')} left as is; upload {mb(up)} in one commit")
    if "README.md" in remote and "README.md" in local:
        old = open(hf_hub_download(repo, "README.md"), encoding="utf-8").read().splitlines()
        new = open(local["README.md"], encoding="utf-8").read().splitlines()
        diff = list(difflib.unified_diff(old, new, "live README.md", "staged README.md", lineterm=""))
        open(os.path.join(work, "README.diff"), "w", encoding="utf-8").write("\n".join(diff) + "\n")
        print(f"  README.md: +{sum(l.startswith('+') for l in diff[2:])} / -{sum(l.startswith('-') for l in diff[2:])} lines"
              f" -> {os.path.join(work, 'README.diff')}")
    return gone

def main():
    ap = argparse.ArgumentParser(description="stage (and with --push upload) a cudalm model + model card to the HF Hub")
    ap.add_argument("model"); ap.add_argument("repo", help="user/name on the Hub")
    ap.add_argument("--recipe", required=True); ap.add_argument("--name", help="file/card name (default: repo name)")
    ap.add_argument("--exe", help="cudalm exe (default: newest cudalmNN*.exe beside export/)")
    ap.add_argument("--hf", choices=["fp32", "bf16", "q8"], help="add a transformers export at the repo root")
    ap.add_argument("--check", metavar="CPU_EXE", help="run hf_check.py against this CPU build before staging")
    ap.add_argument("--ext", action="store_true", help="bench all 12 tasks and add the SciQ..BLiMP table")
    ap.add_argument("--no-opt", action="store_true", help="weights + .env only, no optimizer state")
    ap.add_argument("--rebench", action="store_true"); ap.add_argument("--rerun", action="store_true", help="redo examples")
    ap.add_argument("--push", action="store_true", help="upload the staged folder (needs `hf auth login`)")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--preview", action="store_true", help="show the push plan against the live repo (read-only, no login)")
    ap.add_argument("--prune", action="store_true", help="on push, delete remote files that are not staged (shown by --preview)")
    a = ap.parse_args()

    rec = load_recipe(a.recipe if os.path.exists(a.recipe) else os.path.join(HP, "recipes", a.recipe))
    name = a.name or a.repo.split("/")[-1]
    exe = a.exe or max((p for p in glob.glob(os.path.join(ROOT, "cudalm*.exe")) if re.search(r"cudalm\d+\w?\.exe$", p)),
                       key=os.path.getmtime)
    mbin = a.model if a.model.endswith(".bin") else os.path.join(ROOT, "models", a.model + ".bin")
    if not os.path.exists(mbin): sys.exit("no model " + mbin)
    st = os.path.join(ROOT, "hfpub", name); ck = os.path.join(st, name); os.makedirs(ck, exist_ok=True)
    work = os.path.join(ROOT, "hfpub", "_work", name); os.makedirs(work, exist_ok=True)
    print(f"[hfpub] {mbin} -> {a.repo} | exe {os.path.basename(exe)} | staging {st}")

    # checkpoint files, renamed to the card name (hard links when possible)
    files = []
    base = mbin[:-4]
    for suf in [".bin", ".bin.env"] + ([] if a.no_opt else sorted(p[len(base):] for p in glob.glob(mbin + ".opt*"))):
        src = base + suf
        if not os.path.isfile(src): continue
        dst = os.path.join(ck, name + suf)
        if os.path.exists(dst): os.remove(dst)
        try: os.link(src, dst)
        except OSError: shutil.copy2(src, dst)
        files.append((name + suf, os.path.getsize(src), DESC.get(suf, "")))

    i = info(exe, mbin); P = i["params"]; env = i["env"]
    total, active = P.get("total", 0), P.get("active", P.get("total", 0))
    s = lmeval(exe, mbin, "all" if a.ext else "core", os.path.join(work, "lmeval.log"), a.rebench)
    s["density"] = s["ii"] / math.sqrt(active / 1e6 * total / 1e6)
    s["label"] = rec.get("label") or (f"{name} ({mfmt(total / 1e6)})" if total == active
                                      else f"{name} ({mfmt(total / 1e6)} A{mfmt(active / 1e6)})")
    json.dump({name: {k: s[k] for k in ["label"] + CORE + ["ii", "density"] if k in s}}, open(os.path.join(work, "score.json"), "w"), indent=1)

    # transformers export
    hf_files = ""
    if a.hf:
        hd = os.path.join(work, "hf"); shutil.rmtree(hd, ignore_errors=True)
        if a.check: run([sys.executable, os.path.join(HERE, "hf_check.py"), a.check, mbin, os.path.join(work, "hfcheck")])
        run([exe, "hf", mbin, hd, "fp32" if a.hf == "q8" else a.hf])
        if a.hf == "q8": run([sys.executable, os.path.join(HERE, "hf_q8.py"), hd])
        for f in os.listdir(hd):
            if f == "README.md" or (a.hf == "q8" and f == "model.safetensors") or os.path.isdir(os.path.join(hd, f)): continue
            shutil.copy2(os.path.join(hd, f), os.path.join(st, f))
        w = "model.q8.safetensors" if a.hf == "q8" else "model.safetensors"
        hf_files = (f"\nA {a.hf} transformers export (custom code, `trust_remote_code=True`) is at the repo root:\n"
                    f" - {w}: {mb(os.path.getsize(os.path.join(st, w)))}")

    sp = os.path.join(HP, "scores.json"); scores = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {}
    rows = [dict(scores[c], label=scores[c]["label"]) for c in rec.get("compare", []) if c in scores and c != name] + [s]
    bench = table([("label", "(acc norm except LAMBADA)")] + [(t, HEAD[t]) for t in CORE] + [("ii", "\\*II"), ("density", "\\*\\*Intelligence Density")], rows)
    ext = ""
    if a.ext:
        ext = ("Extra small-model tasks (acc norm; BLiMP acc over its 67 paradigms):\n\n"
               + table([("label", "")] + [(t, HEAD[t]) for t in EXT], [s], bold=False)
               + (f"\n\n{rec['ext_note']}" if rec.get("ext_note") else ""))

    moe, ng = i["E"] > 0, P.get("ngram", 0) > 0
    spec = [("Shape", ("Sparse MoE" if moe else "Dense transformer") + (" + ngrams" if ng else "")),
            ("Hidden Dim", i["D"]), ("Layers", i["L"]), ("Attention heads", i["H"]), ("KV heads", i["KV"]), ("FFN", i["F"])]
    if moe: spec += [("Experts", i["E"]), ("Top-k routing", env.get("CUDALM_TOPK", "default"))]
    spec += [("Context length", i["T"])] + ([("Sliding window", i["win"])] if i["win"] else [])
    spec += [("Vocab", f"{i['V']}" + (f" ({rec['vocab_note']})" if rec.get("vocab_note") else "")),
             ("Optimiser", "Muon 2D, AdamW else" if env.get("CUDALM_MUON", "1") != "0" else "AdamW")]
    if total == active and not ng: spec += [("Parameters", f"{total:,} (FP32)")]
    else:
        spec += [(k[:1].upper() + k[1:] + (" params" if k in ("backbone", "total", "active") else ""), f"{v:,}")
                 for k, v in P.items() if v]
    notes = rec.get("spec_notes", {})   # e.g. {"Ngram": "(Q4)"}
    spec = [(k, f"{v} {notes[k]}" if k in notes else v) for k, v in spec]
    specs = "| Model Specs | # |\n| --- | --- |\n" + "\n".join(f"| {k} | {v} |" for k, v in spec)

    # training summary: stage columns; "run": "auto" reads <model>.bin.run (start/end/tokens) and .env (LR),
    # "run": "<other model>" reads models/<other model>.bin.run (e.g. the stage-A checkpoint)
    stages, tot_tok = [], 0
    for g in rec.get("stages", []):
        g = dict(g)
        rp = mbin + ".run" if g.get("run") == "auto" else os.path.join(ROOT, "models", f"{g.get('run')}.bin.run")
        if g.get("run") and os.path.exists(rp):
            r = dict(re.findall(r"(\w+)=(\S+)", open(rp).read()))
            g.setdefault("steps", int(r["end"]) - int(r["start"])); g.setdefault("total_steps", int(r["end"]))
            g.setdefault("tokens", int(r["tokens"]))
            if "lr" not in g and "CUDALM_LR" in env and g["run"] == "auto":
                lr = env["CUDALM_LR"]; lo = re.sub(r"e([+-])0*(\d)", lambda m: "e" + m.group(1).strip("+") + m.group(2),
                                             f"{float(lr) * float(env.get('CUDALM_LR_MIN', 0.1)):.2g}")
                g["lr"] = f"{lr} falling to {lo}"
        t = g.get("tokens", "")
        g["tok"] = btok(t) + (f" (total {btok(tot_tok + t)})" if stages and isinstance(t, (int, float)) and tot_tok else "")
        if isinstance(t, (int, float)): tot_tok += t
        g["stp"] = (f"{g['steps']:,}" if "steps" in g else "") + (f" (total {g['total_steps']:,})" if stages and "total_steps" in g else "")
        stages.append(g)
    train = "" if not stages else "\n".join(
        ["| | " + " | ".join(g["name"] for g in stages) + " |", "|---|" + "---|" * len(stages)]
        + [f"| {lab} | " + " | ".join(str(g.get(k, "")) for g in stages) + " |"
           for lab, k in (("Steps", "stp"), ("Tokens", "tok"), ("Learning rate", "lr"), ("Time, speed", "time"))])
    dsets = "\n\n".join(f"{k}:\n" + "\n".join(f" - {d}" for d in v) for k, v in rec.get("datasets", {}).items())

    usage = (f"To try the model out yourself, benchmark it or fine tune it, clone [cudalm](https://github.com/Dsg2/cudalm-c), "
             f"build it with `build.py` (or `build.py --cpu`), and put the files from `{name}/` into cudalm's `models` folder "
             f"(folders are created on first run). Then `cudalm run {name} \"prompt\"` or `cudalm lmeval {name}`.")
    if a.hf:
        v = ', variant="q8"' if a.hf == "q8" else ""
        usage += ("\n\nWith transformers (no cudalm needed):\n```python\nimport torch\n"
                  "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
                  f'tok = AutoTokenizer.from_pretrained("{a.repo}", trust_remote_code=True)\n'
                  f'm = AutoModelForCausalLM.from_pretrained("{a.repo}", trust_remote_code=True{v})\n'
                  'ids = torch.tensor([[tok.eos_token_id] + tok.encode("The capital of France is")])  # cudalm starts with EOT\n'
                  "print(tok.decode(m.generate(ids, max_new_tokens=40, do_sample=True, temperature=0.8)[0, 1:]))\n```")

    fm = [f"license: {rec.get('license', 'apache-2.0')}"]
    for k, key in (("language", "language"), ("base_model", "base_model"), ("datasets", "hf_datasets"), ("tags", "tags")):
        if rec.get(key): fm += [f"{k}:"] + [f"- {x}" for x in rec[key]]
    fm += [f"pipeline_tag: {rec.get('pipeline_tag', 'text-generation')}"]
    if a.hf: fm += ["library_name: transformers"] + ([] if rec.get("tags") else ["tags:", "- custom_code"])
    fill = {"frontmatter": "\n".join(fm), "variant": rec.get("variant", "cudalm checkpoint"), "family": rec.get("family", name),
            "files": "\n".join(f" - {n}: {d + ' ' if d else ''}{mb(sz)}" for n, sz, d in files),
            "hf_files": hf_files, "title": rec.get("title", name), "intro": rec.get("intro", "TODO: intro"),
            "images": "\n\n".join(f'<img src="{im["url"]}" width="{im.get("width", 800)}">' for im in rec.get("images", [])),
            "bench_table": bench, "ext_table": ext, "specs_table": specs, "training_table": train, "datasets": dsets,
            "examples": examples(exe, mbin, rec, os.path.join(work, "examples.md"), a.rerun), "usage": usage}
    card = open(os.path.join(HP, rec.get("template", "card.md")), encoding="utf-8").read()
    card = re.sub(r"\{\{(\w+)\}\}", lambda m: str(fill.get(m.group(1), m.group(0))), card)
    card = re.sub(r"\n{3,}", "\n\n", card)
    open(os.path.join(st, "README.md"), "w", encoding="utf-8", newline="\n").write(card)
    left = re.findall(r"\{\{\w+\}\}|TODO", card)
    print(f"[hfpub] staged {len(files)} checkpoint files + README.md ({len(card)} chars) in {st}"
          + (f"; unfilled: {sorted(set(left))}" if left else ""))
    print(f"[hfpub] index {s['ii']:.2f}  density {s['density']:.3f}  params {total:,} / active {active:,}")

    if a.preview or a.push: gone = plan(a.repo, st, a.prune, work)
    if not a.push:
        print("[hfpub] dry run: review README.md" + ("" if a.preview else ", --preview for the push plan") + ", then rerun with --push"); return
    from huggingface_hub import HfApi
    api = HfApi(); api.create_repo(a.repo, private=a.private, exist_ok=True)
    c = api.upload_folder(folder_path=st, repo_id=a.repo, commit_message=f"Upload {name} (hfpub)", delete_patterns=gone or None)
    scores.update(json.load(open(os.path.join(work, "score.json"))))
    json.dump(scores, open(os.path.join(HP, "scores.json"), "w", encoding="utf-8"), indent=1)
    print(f"[hfpub] pushed {c.commit_url if hasattr(c, 'commit_url') else c}; scores.json now has {name}")

if __name__ == "__main__":
    main()
