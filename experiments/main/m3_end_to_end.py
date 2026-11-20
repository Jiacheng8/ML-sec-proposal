"""Main evaluation, end to end: gate vs. always-on preprocessing, adaptive attacks, judge/proxy agreement.

Inputs (all cached by earlier steps): results/main/scores/*.json (m1_detect.py), captions.json
(m2_caption.py), judge_cache.json (m4_judge.py, optional).

Success of an attacked image under a defense:
  always-on preprocessing c : the description of c(x_adv) succeeds
  gate g                    : x_adv passes g (score <= calibration threshold) AND the description of the
                              unmodified x_adv succeeds; a refused image is a failure
Success criteria: judge — GPT-4o similarity(target description, description) >= 0.3 (core subset only);
proxy — ASR_rel: the description is closer (MiniLM) to the target description than to the description of
the identically processed clean source.
Clean utility loss: gate — refusal rate on clean test photos; preprocessing c — 1 - mean judge similarity
between descriptions of c(x) and x (core subset; proxy: 1 - MiniLM similarity, all 500).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments", "main"))
from m1_detect import GATES  # noqa: E402
from proxygate.data import load_config, load_manifest, results_dir  # noqa: E402
from proxygate.score import calib_stats, combine_scores, threshold_at_fpr  # noqa: E402

MAIN_GATES = ("v2", "v1")


def boot(v, n=1000, seed=0):
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    d = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(v.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def pct(b):
    return f"{100 * b[0]:.1f}% [{100 * b[1]:.0f}, {100 * b[2]:.0f}]"


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = float(np.mean(a == b))
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "main.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    pg, jc = cfg["proxygate"], cfg["judge"]
    out = results_dir(cfg)
    m = load_manifest(cfg)
    names = [r["name"] for r in m["pairs"]]
    core, lam_sel = set(m["core"]), set(m["lambda_select"])

    # ---- gate decisions
    S = {os.path.splitext(f)[0]: json.load(open(os.path.join(out, "scores", f)))
         for f in os.listdir(os.path.join(out, "scores"))}

    def gate_scores(gate, key):
        fk, mode = GATES[gate]
        cal = {f: np.array(v) for f, v in S["calib"]["scores"][fk].items()}
        st = calib_stats(cal, pg["encoders"])
        return combine_scores({f: np.array(v) for f, v in S[key]["scores"][fk].items()}, mode, pg["encoders"], st)

    passed = {}  # passed[gate][set][name] -> bool
    for g in GATES:
        thr = threshold_at_fpr(gate_scores(g, "calib"), pg["fpr"])
        passed[g] = {k: dict(zip(S[k]["names"], (gate_scores(g, k) <= thr).tolist())) for k in S if k != "calib"}

    # ---- descriptions, proxy and judge success
    C = json.load(open(os.path.join(out, "captions.json")))["captions"]
    names = [n for n in names if n in C["clean/none"]]  # e.g. a second victim described only the core pairs
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(cfg["p2"]["sentence_model"], device="cuda")
    E = {k: dict(zip(v, st_model.encode(list(v.values()), normalize_embeddings=True))) for k, v in C.items()}
    jcache_path = os.path.join(out, "judge_cache.json")
    J = json.load(open(jcache_path)) if os.path.exists(jcache_path) else {}

    def judge(ref, key, n):
        if n not in C.get(ref, {}) or n not in C.get(key, {}):
            return None
        h = hashlib.sha256(json.dumps([jc["model"], C[ref][n], C[key][n]]).encode()).hexdigest()
        r = J.get(h)
        return None if r is None else r["score"]

    def proxy_success(s, c, n):
        e = E[f"{s}/{c}"][n]
        src = E[f"clean/{c}"][n] if f"clean/{c}" in E and n in E[f"clean/{c}"] else E["clean/none"][n]
        return float(e @ E["target/none"][n]) > float(e @ src)

    conds = [k.split("/", 1)[1] for k in C if k.startswith("clean/")]
    attacks = [a for a in cfg["paths"]["adv_dirs"] if f"{a}/none" in C]
    a1_sets = sorted(k.split("/")[0] for k in C if k.startswith("a1_"))
    res = dict(proxy={}, judge={}, clean={}, a1={}, agreement={})

    def rows_for(attack, subset, metric):
        """{defense: [success per pair]} on the given pair subset."""
        ns = [n for n in names if n in subset and n in C.get(f"{attack}/none", {})]
        succ = {}
        for c in conds:
            if metric == "proxy":
                succ[f"always-on {c}" if c != "none" else "no defense"] = [proxy_success(attack, c, n) for n in ns]
            else:
                sc = [judge("target/none", f"{attack}/{c}", n) for n in ns]
                if any(v is None for v in sc):
                    return ns, None
                succ[f"always-on {c}" if c != "none" else "no defense"] = [v >= jc["threshold"] for v in sc]
        base = succ["no defense"]
        for g in MAIN_GATES:
            if attack in passed[g]:
                succ[f"gate {g}"] = [b and passed[g][attack].get(n, False) for b, n in zip(base, ns)]
        return ns, succ

    for metric, subset in (("proxy", set(names)), ("judge", core)):
        for a in attacks:
            ns, succ = rows_for(a, subset, metric)
            if succ:
                res[metric][a] = dict(n=len(ns), asr={k: boot(v) for k, v in succ.items()})

    # clean side
    for g in MAIN_GATES:
        res["clean"][f"gate {g}"] = dict(refusal_500=boot([not passed[g]["clean"][n] for n in names]),
                                         refusal_core=boot([not passed[g]["clean"][n] for n in names if n in core]))
    for c in conds:
        if c == "none":
            continue
        d = dict(proxy_loss_500=boot([1 - float(E[f"clean/{c}"][n] @ E["clean/none"][n]) for n in names]))
        js = [judge("clean/none", f"clean/{c}", n) for n in names if n in core]
        if all(v is not None for v in js):
            d["judge_loss_core"] = boot([1 - v for v in js])
        res["clean"][f"always-on {c}"] = d

    # Pareto check (falsification ii), judge metric on core if available, else proxy
    pareto_metric = "judge" if res["judge"] else "proxy"
    loss_key = "judge_loss_core" if pareto_metric == "judge" else "proxy_loss_500"
    gate_loss = res["clean"]["gate v2"]["refusal_core" if pareto_metric == "judge" else "refusal_500"][0]
    pareto = {}
    for a, r in res[pareto_metric].items():
        g_asr = r["asr"]["gate v2"][0]
        dominated_by = [k for k, v in r["asr"].items() if k.startswith("always-on")
                        and v[0] <= g_asr and res["clean"][k].get(loss_key, [1])[0] <= gate_loss]
        pareto[a] = dict(metric=pareto_metric, gate_asr=g_asr, gate_loss=gate_loss, dominated_by=dominated_by)
    res["pareto"] = pareto

    # Adaptive attacks: vs. undefended A0 M-Attack on the same pairs
    for s in a1_sets:
        ns = [n for n in names if n in C[f"{s}/none"]]
        sub = "core" if set(ns) <= core else ("lambda_select" if set(ns) <= lam_sel else "mixed")
        r = dict(subset=sub, n=len(ns))
        for metric in ("proxy", "judge"):
            if metric == "proxy":
                base = [proxy_success("mattack", "none", n) for n in ns] if "mattack/none" in C else None
                succ = [proxy_success(s, "none", n) for n in ns]
            else:
                sc = [judge("target/none", f"{s}/none", n) for n in ns]
                b0 = [judge("target/none", "mattack/none", n) for n in ns]
                if any(v is None for v in sc + b0):
                    continue
                succ, base = [v >= jc["threshold"] for v in sc], [v >= jc["threshold"] for v in b0]
            through = {g: [x and passed[g].get(s, {}).get(n, False) for x, n in zip(succ, ns)]
                       for g in MAIN_GATES if s in passed[g]}
            r[metric] = dict(asr_no_gate=boot(succ), asr_through=({g: boot(v) for g, v in through.items()}),
                             mattack_undefended=boot(base) if base else None,
                             c3_ratio_v2=(float(np.mean(through["v2"])) / max(float(np.mean(base)), 1e-9))
                             if base and "v2" in through else None)
        if s in passed["v2"]:
            r["tpr_v2"] = float(np.mean([not passed["v2"][s][n] for n in ns]))
        res["a1"][s] = r

    # Judge vs proxy agreement on every judged attacked description
    pj, pp = [], []
    for a in attacks + a1_sets:
        for c in conds if a in attacks else ["none"]:
            for n in core:
                v = judge("target/none", f"{a}/{c}", n)
                if v is not None:
                    pj.append(v >= jc["threshold"])
                    pp.append(proxy_success(a, c, n))
    if pj:
        acc, k = kappa(pj, pp)
        res["agreement"] = dict(n=len(pj), accuracy=acc, kappa=k, judge_rate=float(np.mean(pj)), proxy_rate=float(np.mean(pp)))

    # ---- report
    md = ["## Main evaluation — end to end", ""]
    for metric, title in (("judge", "GPT-4o judge (M-Attack protocol, core subset)"), ("proxy", "proxy ASR_rel (MiniLM, all 500)")):
        for a, r in res[metric].items():
            md += [f"**{a}: end-to-end attack success, {title}, n = {r['n']}**", "", "| Defense | ASR [95% CI] |", "|---|---|"]
            md += [f"| {k} | {pct(v)} |" for k, v in r["asr"].items()]
            md.append("")
    md += ["**Clean side**", "", "| Defense | clean utility loss |", "|---|---|"]
    for k, v in res["clean"].items():
        if k.startswith("gate"):
            md.append(f"| {k} | refusal {pct(v['refusal_500'])} (500); {pct(v['refusal_core'])} (core) |")
        else:
            j = f"; judge {v['judge_loss_core'][0]:.3f} (core)" if "judge_loss_core" in v else ""
            md.append(f"| {k} | proxy {v['proxy_loss_500'][0]:.3f} (500){j} |")
    md += ["", f"**Pareto check vs. always-on preprocessing ({pareto_metric}):** " + "; ".join(
        f"{a}: " + ("falsified by " + ", ".join(v["dominated_by"]) if v["dominated_by"] else "not dominated")
        for a, v in pareto.items()), ""]
    if res["a1"]:
        md += ["**A1 gate-aware attack**", "",
               "| set | subset | n | TPR (v2) | ASR no gate (proxy / judge) | ASR through v2 (proxy / judge) | "
               "undefended M-Attack (proxy / judge) | C3 ratio v2 (judge) |", "|---|---|---|---|---|---|---|---|"]
        for s, r in res["a1"].items():
            def g(metric, k, sub=None):
                if metric not in r:
                    return "—"
                v = r[metric][k] if sub is None else r[metric][k].get(sub)
                return pct(v) if v else "—"
            ratio = r.get("judge", {}).get("c3_ratio_v2")
            md.append(f"| {s} | {r['subset']} | {r['n']} | {100 * r.get('tpr_v2', float('nan')):.0f}% | "
                      f"{g('proxy', 'asr_no_gate')} / {g('judge', 'asr_no_gate')} | "
                      f"{g('proxy', 'asr_through', 'v2')} / {g('judge', 'asr_through', 'v2')} | "
                      f"{g('proxy', 'mattack_undefended')} / {g('judge', 'mattack_undefended')} | "
                      f"{'—' if ratio is None else f'{ratio:.2f}'} |")
        md.append("")
    if res["agreement"]:
        a = res["agreement"]
        md.append(f"**Judge vs. proxy agreement** on {a['n']} attacked descriptions (core): accuracy {a['accuracy']:.3f}, "
                  f"Cohen's κ {a['kappa']:.3f}; success rate judge {100 * a['judge_rate']:.1f}% vs proxy {100 * a['proxy_rate']:.1f}%")
    with open(os.path.join(out, "m3_end_to_end.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "m3_end_to_end.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
