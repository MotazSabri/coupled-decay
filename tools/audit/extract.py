"""Extract optimizer constructions and weight-decay settings from cloned repositories.

Usage (one repo, used by run_audit.sh):  python -I extract.py one <owner/repo> <clone_dir> <out_json>

Per repo it records, for every call to Adam / AdamW / SGD / other torch.optim optimizers (Python AST):
  file, line, optimizer, weight_decay source (absent | literal | expression), literal value, expression text,
  the source line; plus argparse defaults for weight-decay-like arguments, weight-decay and optimizer values
  found in config files (yaml/json) and shell scripts, and indirect optimizer selection (timm opt strings,
  getattr(torch.optim, ...), optimizer-name strings). Notebooks: code cells are parsed too.
"""
import ast
import json
import os
import re
import sys

OPT_NAMES = {"Adam", "AdamW", "SGD", "RMSprop", "Adagrad", "Adadelta", "Adamax", "NAdam", "RAdam", "Lamb", "LAMB",
             "SparseAdam", "FusedAdam", "DeepSpeedCPUAdam", "AdamP", "SGDP", "Lion", "LARS"}
WD_ARG = re.compile(r"^-{1,2}(weight[_-]?decay|wd|w[_-]?decay|decay|l2|l2[_-]?reg|reg[_-]?coef|lr[_-]?decay[_-]?wd)$", re.I)
WD_KEY = re.compile(r"^(weight[_-]?decay|wd|w[_-]?decay|l2[_-]?reg|optim[_-]?wd)$", re.I)
OPT_KEY = re.compile(r"^(opt|optim|optimizer|optimiser|optimizer[_-]?name|opt[_-]?name|optimizer[_-]?type)$", re.I)
SKIP_DIRS = {".git", "node_modules", "site-packages", "venv", ".venv", "env", "__pycache__", "third_party", "external"}


def call_name(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = call_name(func.value)
        return f"{base}.{func.attr}" if base else func.attr
    return None


def literal(node):
    try:
        v = ast.literal_eval(node)
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    except Exception:
        return None


def seg(src_lines, node):
    i = getattr(node, "lineno", 1) - 1
    return src_lines[i].strip()[:240] if 0 <= i < len(src_lines) else ""


def analyse_py(src, rel):
    out = {"calls": [], "argparse_wd": [], "argparse_opt": [], "indirect": [], "optax": []}
    try:
        tree = ast.parse(src)
    except Exception:
        return None
    lines = src.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = call_name(node.func) or ""
        short = name.split(".")[-1]
        # optimizer constructions
        if short in OPT_NAMES and (name == short or any(k in name for k in ("optim", "torch", "apex", "timm",
                                                                                "deepspeed", "bnb", "keras"))):
            wd = None
            for kw in node.keywords:
                if kw.arg in ("weight_decay", "wd", "decay"):
                    wd = kw.value
            if wd is None and short == "Adam" and len(node.args) >= 5:      # Adam(params, lr, betas, eps, wd)
                wd = node.args[4]
            if wd is None and short == "SGD" and len(node.args) >= 5:       # SGD(params, lr, momentum, dampening, wd)
                wd = node.args[4]
            rec = {"file": rel, "line": node.lineno, "opt": short, "qual": name, "code": seg(lines, node)}
            if wd is None:
                rec["wd_src"] = "absent"
            elif literal(wd) is not None:
                rec["wd_src"], rec["wd"] = "literal", literal(wd)
            else:
                rec["wd_src"], rec["wd_expr"] = "expr", ast.unparse(wd)[:120]
            out["calls"].append(rec)
        # argparse
        if short == "add_argument" and node.args:
            flags = [literal_str(a) for a in node.args if literal_str(a)]
            default = next((kw.value for kw in node.keywords if kw.arg == "default"), None)
            dval = literal(default) if default is not None else None
            dstr = literal_str(default) if default is not None else None
            for fl in flags:
                if WD_ARG.match(fl):
                    out["argparse_wd"].append({"file": rel, "line": node.lineno, "flag": fl, "default": dval,
                                               "code": seg(lines, node)})
                if re.match(r"^-{1,2}(opt|optim|optimizer|optimiser)$", fl, re.I):
                    out["argparse_opt"].append({"file": rel, "line": node.lineno, "flag": fl, "default": dstr,
                                                "code": seg(lines, node)})
        # indirect selection
        if short == "getattr" and len(node.args) >= 2 and "optim" in (call_name(node.args[0]) or ""):
            out["indirect"].append({"file": rel, "line": node.lineno, "kind": "getattr(optim)", "code": seg(lines, node)})
        if short in ("create_optimizer", "create_optimizer_v2", "build_optimizer", "get_optimizer", "make_optimizer"):
            out["indirect"].append({"file": rel, "line": node.lineno, "kind": short, "code": seg(lines, node)})
        if name.startswith("optax.") and short in ("adam", "adamw", "add_decayed_weights", "chain", "sgd"):
            out["optax"].append({"file": rel, "line": node.lineno, "fn": short, "code": seg(lines, node)})
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and "optim.__dict__" in ast.unparse(node.value):
            out["indirect"].append({"file": rel, "line": node.lineno, "kind": "optim.__dict__", "code": seg(lines, node)})
    return out


def literal_str(node):
    try:
        v = ast.literal_eval(node)
        return v if isinstance(v, str) else None
    except Exception:
        return None


def walk_cfg(obj, path, rel, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            kp = f"{path}.{k}" if path else str(k)
            if isinstance(k, str) and WD_KEY.match(k) and isinstance(v, (int, float)) and not isinstance(v, bool):
                out["cfg_wd"].append({"file": rel, "key": kp, "value": float(v)})
            if isinstance(k, str) and OPT_KEY.match(k) and isinstance(v, str):
                out["cfg_opt"].append({"file": rel, "key": kp, "value": v})
            if isinstance(k, str) and OPT_KEY.match(k) and isinstance(v, dict):
                t = v.get("type") or v.get("name") or v.get("_target_")
                if isinstance(t, str):
                    out["cfg_opt"].append({"file": rel, "key": kp + ".type", "value": t})
            walk_cfg(v, kp, rel, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            walk_cfg(v, f"{path}[{i}]", rel, out)


SH_WD = re.compile(r"--(weight[_-]?decay|wd|w[_-]?decay|decay|l2)[=\s]+([0-9.eE+-]+)")
SH_OPT = re.compile(r"--(opt|optim|optimizer|optimiser)[=\s]+([A-Za-z_]+)")


def analyse_repo(path):
    res = {"py_files": 0, "parse_fail": 0, "calls": [], "argparse_wd": [], "argparse_opt": [], "indirect": [],
           "optax": [], "cfg_wd": [], "cfg_opt": [], "sh_wd": [], "sh_opt": []}
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in files:
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, path)
            try:
                if os.path.getsize(fp) > 3_000_000:
                    continue
                txt = open(fp, encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            if fn.endswith(".py") or fn.endswith(".ipynb"):
                src = txt
                if fn.endswith(".ipynb"):
                    try:
                        nb = json.loads(txt)
                        src = "\n".join("".join(c.get("source", "")) for c in nb.get("cells", [])
                                        if c.get("cell_type") == "code")
                        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
                    except Exception:
                        continue
                res["py_files"] += 1
                a = analyse_py(src, rel)
                if a is None:
                    res["parse_fail"] += 1
                    continue
                for k in ("calls", "argparse_wd", "argparse_opt", "indirect", "optax"):
                    res[k] += a[k]
            elif fn.endswith((".yaml", ".yml", ".json")):
                try:
                    if fn.endswith(".json"):
                        obj = json.loads(txt)
                    else:
                        import yaml
                        obj = yaml.safe_load(txt)
                except Exception:
                    continue
                walk_cfg(obj, "", rel, res)
            elif fn.endswith(".sh") or fn.endswith((".cfg", ".ini", ".toml")):
                for m in SH_WD.finditer(txt):
                    try:
                        res["sh_wd"].append({"file": rel, "flag": m.group(1), "value": float(m.group(2))})
                    except ValueError:
                        pass
                for m in SH_OPT.finditer(txt):
                    res["sh_opt"].append({"file": rel, "flag": m.group(1), "value": m.group(2)})
    return res


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "one":
        repo, clone_dir, out_json = sys.argv[2:5]
        if not os.path.isdir(clone_dir):
            rec = {"status": "missing"}
        else:
            rec = analyse_repo(clone_dir)
            rec["status"] = "ok"
        rec["repo"] = repo
        json.dump(rec, open(out_json, "w"))
        print(f"{repo}: {rec.get('py_files', 0)} py files, {len(rec.get('calls', []))} optimizer calls")
        return
    sys.exit("usage: extract.py one <owner/repo> <clone_dir> <out_json>")


if __name__ == "__main__":
    main()
