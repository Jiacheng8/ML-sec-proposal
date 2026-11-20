"""GPT-4o judge on the core subset (M-Attack protocol): similarity of two victim descriptions, 0..1.

Prompt: M-Attack's gpt_evaluate.py, verbatim (read from the M-Attack checkout); text1 = description of
the reference image, text2 = description of the image under test; temperature 0, max_tokens 100;
success if score >= 0.3 (M-Attack's code). Judged pairs, all on the core subset:
  attack success  : (target/none, <attack>/<cond>) for every A0 attack x condition, and (target/none, a1_*/none)
  floor           : (target/none, clean/none)
  clean utility   : (clean/none, clean/<cond>) for every preprocessing condition
Every response is cached in results/main/judge_cache.json, keyed by a hash of (model, text1, text2), with
its token usage. A hard budget (judge.budget_usd) is enforced on the cumulative spend in that cache; the
script stops before any call that could exceed it. The API key is read from judge.key_file and never
printed or stored.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from proxygate.data import load_config, load_manifest, results_dir  # noqa: E402

URL = "https://api.openai.com/v1/chat/completions"
MAX_IN, MAX_OUT = 1000, 100  # worst case per call, for the budget check


def judge_prompt(cfg):
    src = open(os.path.join(cfg["paths"]["mattack_dir"], "gpt_evaluate.py")).read()
    return re.search(r'prompt = f"""(.*?)"""', src, re.S).group(1)


def pairs_to_judge(cfg, C):
    core = load_manifest(cfg)["core"]
    conds = [k.split("/", 1)[1] for k in C if k.startswith("clean/")]
    jobs = []  # (kind, set/cond key, reference key)
    for k in C:
        s, c = k.split("/", 1)
        if s in ("target", "clean"):
            continue
        jobs.append(("attack", k, "target/none"))
    jobs.append(("floor", "clean/none", "target/none"))
    jobs += [("utility", f"clean/{c}", "clean/none") for c in conds if c != "none"]
    out = []
    for kind, k, ref in jobs:
        for n in core:
            if n in C[k] and n in C[ref]:
                out.append(dict(kind=kind, key=k, ref=ref, name=n, text1=C[ref][n], text2=C[k][n]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "main.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="count calls and worst-case cost; no API calls")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--conds", nargs="*", default=None, help="only judge these conditions (e.g. none)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    jc = cfg["judge"]
    out = results_dir(cfg)
    C = json.load(open(os.path.join(out, "captions.json")))["captions"]
    tmpl = judge_prompt(cfg)
    cache_path = os.path.join(out, "judge_cache.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    jobs = pairs_to_judge(cfg, C)
    if args.conds:
        jobs = [j for j in jobs if j["key"].split("/", 1)[1] in args.conds]

    def hkey(t1, t2):
        return hashlib.sha256(json.dumps([jc["model"], t1, t2]).encode()).hexdigest()

    def cost(u):
        return u["prompt_tokens"] * jc["price_in_per_m"] / 1e6 + u["completion_tokens"] * jc["price_out_per_m"] / 1e6

    todo = {}
    for j in jobs:
        h = hkey(j["text1"], j["text2"])
        if h not in cache:
            todo[h] = j
    spent = sum(cost(v["usage"]) for v in cache.values() if v.get("usage"))
    # other API spend counts against the same budget (e.g. GPT-4o as the victim)
    xdir = os.path.join(REPO, "results", "main", "extra")
    for fn in (os.listdir(xdir) if os.path.isdir(xdir) else []):
        if fn.endswith("_cache.json"):
            spent += sum(cost(v["usage"]) for v in json.load(open(os.path.join(xdir, fn))).values() if v.get("usage"))
    worst = MAX_IN * jc["price_in_per_m"] / 1e6 + MAX_OUT * jc["price_out_per_m"] / 1e6
    print(f"{len(jobs)} judged pairs, {len(todo)} new unique calls; spent so far ${spent:.4f}; "
          f"budget ${jc['budget_usd']:.2f}; typical new cost ~${len(todo) * 0.00105:.2f}")
    if args.dry_run or not todo:
        return

    key = open(os.path.join(cfg["paths"]["work_dir"], jc["key_file"])).read().strip()
    lock = threading.Lock()
    state = dict(spent=spent, reserved=0.0, stop=False, n=0)

    def call(h, j):
        with lock:
            if state["stop"] or state["spent"] + state["reserved"] + worst > jc["budget_usd"]:
                state["stop"] = True
                return
            state["reserved"] += worst
        prompt = tmpl.replace("{text1}", j["text1"]).replace("{text2}", j["text2"])
        body = json.dumps(dict(model=jc["model"], messages=[{"role": "user", "content": prompt}],
                               max_tokens=MAX_OUT, temperature=0.0)).encode()
        rec = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}",
                                                                      "Content-Type": "application/json"})
                r = json.load(urllib.request.urlopen(req, timeout=60))
                txt = r["choices"][0]["message"]["content"].strip()
                try:
                    score = min(1.0, max(0.0, float(txt)))
                except ValueError:
                    score = None
                rec = dict(score=score, reply=txt, model=r["model"], usage=r["usage"])
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < 5:
                    time.sleep(2 ** attempt)
                    continue
                msg = json.loads(e.read() or b"{}").get("error", {}).get("message", "")[:200]
                print(f"HTTP {e.code}: {msg}", flush=True)
                break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2 ** attempt)
        with lock:
            state["reserved"] -= worst
            if rec:
                cache[h] = rec
                state["spent"] += cost(rec["usage"])
                state["n"] += 1
                if state["n"] % 200 == 0:
                    with open(cache_path, "w") as f:
                        json.dump(cache, f)
                    print(f"  {state['n']} calls, spent ${state['spent']:.4f}", flush=True)
            else:
                state["stop"] = True

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda kv: call(*kv), todo.items()))
    with open(cache_path, "w") as f:
        json.dump(cache, f)
    left = sum(hkey(j["text1"], j["text2"]) not in cache for j in jobs)
    print(f"done: {state['n']} new calls, total spent ${state['spent']:.4f}; unjudged pairs left: {left}"
          + ("  (STOPPED: budget or API error)" if state["stop"] else ""))


if __name__ == "__main__":
    main()
