"""Classify each repo from extract.py output.
Usage: python -I classify.py <per_repo_json_dir> <sample.csv> <out.csv> <evidence.md>

Labels (automatic; every 'flag' label is then verified by hand):
  no_code              clone failed or no Python files
  adam_wd_literal      torch Adam built with a literal non-zero weight_decay        -> flag
  adam_wd_variable     torch Adam built with weight_decay from a variable, and some non-zero value for a
                       weight-decay argument/config exists in the repo                -> flag
  adam_wd_var_zero     Adam with a variable weight_decay whose every found value is 0
  adam_wd_unresolved   Adam with a variable weight_decay, no value found              -> flag (lower confidence)
  adam_indirect        Adam chosen by name (timm/getattr/config) and a non-zero wd configured -> flag
  adam_no_wd           Adam only without weight_decay (or literal 0)
  adamw_only / sgd_only / other   no Adam at all
"""
import csv
import json
import re
import sys

COUPLED_FRAMEWORK_EXCLUDE = ("keras", "tf.", "tensorflow")   # Keras/TF weight_decay on Adam is decoupled


def tail(expr):
    t = re.split(r"[.\[\]'\"]+", expr.strip())
    t = [x for x in t if x]
    return t[-1].lower() if t else expr.lower()


def classify(rec):
    if rec.get("status") != "ok" or rec.get("py_files", 0) == 0:
        return "no_code", {}
    calls = rec["calls"]
    adam = [c for c in calls if c["opt"] == "Adam" and not any(k in c["qual"] for k in COUPLED_FRAMEWORK_EXCLUDE)]
    has_adamw = any(c["opt"] == "AdamW" for c in calls)
    has_sgd = any(c["opt"] == "SGD" for c in calls)
    wd_vals = ([a["default"] for a in rec["argparse_wd"] if isinstance(a.get("default"), (int, float))]
               + [c["value"] for c in rec["cfg_wd"]] + [s["value"] for s in rec["sh_wd"]])
    pos_vals = sorted({float(v) for v in wd_vals if v and float(v) > 0})
    opt_strings = ([a.get("default") or "" for a in rec["argparse_opt"]] + [c["value"] for c in rec["cfg_opt"]]
                   + [s["value"] for s in rec["sh_opt"]])
    adam_named = [s for s in opt_strings if isinstance(s, str) and s.strip().lower() in ("adam", "torch.optim.adam",
                                                                                         "optim.adam")]
    ev = {"adam_calls": adam, "pos_wd_values": pos_vals, "adam_named": adam_named,
          "argparse_wd": rec["argparse_wd"], "cfg_wd_pos": [c for c in rec["cfg_wd"] if c["value"] > 0][:12],
          "sh_wd_pos": [s for s in rec["sh_wd"] if s["value"] > 0][:12], "indirect": rec["indirect"][:8],
          "cfg_opt": rec["cfg_opt"][:12], "sh_opt": rec["sh_opt"][:12]}
    lit = [c for c in adam if c["wd_src"] == "literal" and c["wd"] > 0]
    var = [c for c in adam if c["wd_src"] == "expr"]
    if lit:
        return "adam_wd_literal", ev
    if var:
        tails = {tail(c["wd_expr"]) for c in var}
        ev["wd_expr_tails"] = sorted(tails)
        if pos_vals:
            return "adam_wd_variable", ev
        if wd_vals:
            return "adam_wd_var_zero", ev
        return "adam_wd_unresolved", ev
    if adam_named and pos_vals and (rec["indirect"] or not adam):
        return "adam_indirect", ev
    if adam:
        return "adam_no_wd", ev
    if has_adamw:
        return "adamw_only", ev
    if has_sgd:
        return "sgd_only", ev
    return "other", ev


def main():
    import os
    jdir, sample_csv = sys.argv[1], sys.argv[2]
    sys.argv = [sys.argv[0], None, sys.argv[3], sys.argv[4]]
    meta = {r["repo"]: r for r in csv.DictReader(open(sample_csv))}
    data = {}
    for r in meta:
        fp = os.path.join(jdir, r.replace("/", "_") + ".json")
        rec = json.load(open(fp)) if os.path.exists(fp) else {"status": "not_run"}
        rec["meta"] = meta[r]
        data[r] = rec
    rows, md = [], ["# Evidence for flagged repositories\n"]
    for repo, rec in data.items():
        lab, ev = classify(rec)
        m = rec.get("meta", {})
        opts = sorted({c["opt"] for c in rec.get("calls", [])})
        rows.append({"repo": repo, "group": m.get("group"), "year": m.get("year"), "venue": m.get("venue"),
                     "label": lab, "optimizers": " ".join(opts), "py_files": rec.get("py_files", 0),
                     "pos_wd_values": " ".join(f"{v:g}" for v in ev.get("pos_wd_values", []))})
        if lab in ("adam_wd_literal", "adam_wd_variable", "adam_wd_unresolved", "adam_indirect"):
            md.append(f"## {repo}  [{lab}]  ({m.get('venue')} {m.get('year')})\n")
            for c in ev["adam_calls"][:10]:
                wd = c.get("wd", c.get("wd_expr", "-"))
                md.append(f"- Adam `{c['file']}:{c['line']}` wd={c['wd_src']}:{wd} :: `{c['code']}`")
            for a in ev["argparse_wd"][:6]:
                md.append(f"- argparse `{a['file']}:{a['line']}` {a['flag']} default={a['default']}")
            for c in ev["cfg_wd_pos"][:6]:
                md.append(f"- config `{c['file']}` {c['key']}={c['value']:g}")
            for s in ev["sh_wd_pos"][:6]:
                md.append(f"- script `{s['file']}` --{s['flag']} {s['value']:g}")
            for c in (ev["cfg_opt"] + ev["sh_opt"])[:6]:
                md.append(f"- optimizer setting `{c['file']}` {c.get('key', c.get('flag'))}={c['value']}")
            for i in ev["indirect"][:4]:
                md.append(f"- indirect `{i['file']}:{i['line']}` {i['kind']} :: `{i['code']}`")
            md.append("")
    w = csv.DictWriter(open(sys.argv[2], "w", newline=""), list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    open(sys.argv[3], "w").write("\n".join(md))
    from collections import Counter
    print(Counter(r["label"] for r in rows).most_common())


if __name__ == "__main__":
    main()
