"""Round-2 WP0: inventory of the laptop mirror (file counts + SHA-256) and verification against round-1 manifests.

Writes
  docs/R2_INVENTORY.md        human-readable inventory with a status per artefact needed by PLAN_ROUND2 §4
  configs/r2_inventory.json   machine-readable hashes (shipped to the VM by push_code; `gla r2verify` checks uploads)

Status values: present (hash recorded, manifest/lock check passed where one exists) · regenerate (missing from the
mirror, rebuilt deterministically on the VM and verified there) · not needed (missing, no round-2 step uses it) ·
MISSING (needed, cannot be regenerated -> blocks).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd

from gla.utils.config import repo_path

ARMS_R1 = ("A0", "A1", "A2", "A3", "A7")
SYNTH_KINDS = ("cp", "hardpaste", "diff", "empty", "empty_fp")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_digest(d: Path, pattern: str = "*.png") -> tuple[int, str]:
    """(count, sha256 over sorted 'name sha' lines) for files matching pattern in d."""
    files = sorted(d.glob(pattern))
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.name} {sha256(f)}\n".encode())
    return len(files), h.hexdigest()


def build_inventory(mirror: Path) -> dict:
    """Collect hashes and checks. Pure function of the mirror contents (plus results/ANALYSIS_LOCK)."""
    m = Path(mirror)
    inv: dict = dict(files={}, dirs={}, checks=[], items=[])

    def rec_file(rel: str) -> bool:
        p = m / rel
        if p.exists():
            inv["files"][rel] = sha256(p)
            return True
        return False

    def item(name: str, status: str, detail: str, needed_by: str):
        inv["items"].append(dict(name=name, status=status, detail=detail, needed_by=needed_by))

    def check(name: str, ok: bool, detail: str):
        inv["checks"].append(dict(name=name, ok=bool(ok), detail=detail))

    # ---- cache/meta + splits
    for rel in ("cache/meta/images.parquet", "cache/meta/lesions.parquet"):
        item(rel, "present" if rec_file(rel) else "MISSING", "", "all lists, truth, arms")
    if (m / "cache/meta/manifest.json").exists():
        man = json.loads((m / "cache/meta/manifest.json").read_text())
        n_img = len(pd.read_parquet(m / "cache/meta/images.parquet"))
        n_les = len(pd.read_parquet(m / "cache/meta/lesions.parquet"))
        check("meta counts vs manifest", (n_img, n_les) == (man.get("n_images"), man.get("n_lesions")),
              f"images {n_img} / lesions {n_les} vs manifest {man.get('n_images')} / {man.get('n_lesions')}")
    for rel in ["cache/splits/folds.parquet"] + [f"cache/splits/fold{f}.json" for f in range(3)]:
        item(rel, "present" if rec_file(rel) else "MISSING", "VM asserts byte equality after `gla splits`",
             "all lists (R replication)")
    if (m / "cache/splits/manifest.json").exists():
        man = json.loads((m / "cache/splits/manifest.json").read_text())
        ok = True; det = []
        for st in man.get("stats", []):
            f = st["fold"]; L = json.loads((m / f"cache/splits/fold{f}.json").read_text())
            ok &= len(L["test"]) == st["images"]; det.append(f"f{f} test {len(L['test'])}/{st['images']}")
        check("splits test sizes vs manifest (seed %s)" % man.get("seed"), ok, ", ".join(det))

    # ---- synthetic pools
    for f in range(3):
        base = f"artifacts/synth/fold{f}"
        ok_order = rec_file(f"{base}/diff_order.json")
        item(f"{base}/diff_order.json", "present" if ok_order else "MISSING", "", "A2/A3/S5CP/S5DF/S5MX/S5HC site order")
        for kind in SYNTH_KINDS:
            d = m / base / kind
            ok_idx = rec_file(f"{base}/{kind}/index.parquet")
            n_png, dg = dir_digest(d) if d.exists() else (0, "")
            inv["dirs"][f"{base}/{kind}"] = dict(n_png=n_png, digest=dg)
            n_idx = len(pd.read_parquet(d / "index.parquet")) if ok_idx else -1
            needed = {"cp": "A2, S5CP, S5MX, S5HC (polygon boxes)", "diff": "A3, S5DF, S5MX",
                      "hardpaste": "CP-fallback count (WP1)", "empty": "polygon boxes (cross-check)",
                      "empty_fp": "fp_empty / fp_clean / fp_cpnull site list"}[kind]
            st = "present" if ok_idx and n_png >= n_idx > 0 else "MISSING"
            item(f"{base}/{kind}/", st, f"{n_png} PNG, index {n_idx} rows", needed)
            man_p = d / "manifest.json"
            if man_p.exists():
                man = json.loads(man_p.read_text())
                exp = man.get("accepted_sites", man.get("n"))
                check(f"{base}/{kind} PNG count vs manifest", exp is None or exp == n_png, f"{n_png} vs {exp}")
            elif kind in ("cp", "hardpaste") and (m / base / "manifest_cp_sites.json").exists():
                man = json.loads((m / base / "manifest_cp_sites.json").read_text())
                check(f"{base}/{kind} PNG count vs manifest_cp_sites", man.get("n") == n_png, f"{n_png} vs {man.get('n')}")
        if ok_order:
            order = json.loads((m / base / "diff_order.json").read_text())
            idx = pd.read_parquet(m / base / "diff" / "index.parquet") if (m / base / "diff" / "index.parquet").exists() else None
            if idx is not None:
                check(f"fold{f} diff_order == diff index sites", set(order) == set(idx.site_id), f"{len(order)} sites")
            cp = pd.read_parquet(m / base / "cp" / "index.parquet") if (m / base / "cp" / "index.parquet").exists() else None
            if cp is not None:
                check(f"fold{f} diff_order ⊂ cp sites", set(order) <= set(cp.site_id), "")

    # ---- round-1 runs (weights) + predictions (verified against results/ANALYSIS_LOCK)
    lock_p = repo_path("results", "ANALYSIS_LOCK")
    lock = json.loads(lock_p.read_text()) if lock_p.exists() else {"runs": {}}
    for a in ARMS_R1:
        for f in range(3):
            n = f"{a}_f{f}_s0"
            w = f"runs/{n}/weights/last.pt"
            need = "hard-negative mining (A1); fp_cpnull of round-1 models" if a == "A1" else "fp_cpnull of round-1 models"
            item(w, "present" if rec_file(w) else "MISSING", "", need)
            rec_file(f"runs/{n}/manifest.json")
            for pq in sorted((m / "preds" / n).glob("*.parquet")):
                rel = f"preds/{n}/{pq.name}"
                rec_file(rel)
                exp = lock["runs"].get(n, {}).get(pq.name)
                if exp is not None:
                    check(f"{rel} vs ANALYSIS_LOCK", inv["files"][rel] == exp, inv["files"][rel][:12])
            item(f"preds/{n}/", "present" if (m / "preds" / n / "test.parquet").exists() else "MISSING",
                 "hashes checked against results/ANALYSIS_LOCK", "WP1 re-analysis; v2 lock re-verification")

    # ---- items not on the mirror
    for f in range(3):
        sp = m / f"artifacts/sites/fold{f}"
        have = (sp / "sites.parquet").exists() and (sp / "fp_sites.parquet").exists()
        if have:
            rec_file(f"artifacts/sites/fold{f}/sites.parquet"); rec_file(f"artifacts/sites/fold{f}/fp_sites.parquet")
        item(f"artifacts/sites/fold{f}/{{sites,fp_sites,placement,calib}}", "present" if have else "regenerate",
             "never synced in round 1. Polygon BOXES (S box rule) come from synth/*/{cp,empty,empty_fp}/index.parquet "
             "(= site polygon bbox x scale, gen/cp.py). Polygons (cpnull, harm, proc) and calib.json are rebuilt "
             "on the VM by `gla sites` (deterministic seeds) and verified against those index boxes by `gla sites-verify`; "
             "on mismatch the polygon-dependent extras use an ellipse inscribed in the index box (logged)",
             "fp_cpnull (secondary), S5HC (pri 6), S5PR (pri 7)")
    item("artifacts/banks", "not needed", "memorisation banks; round 2 generates no new diffusion lesions "
         "(harmonised CP is exempt from the memo filter, plan WP7); the M4 recheck embeds crops on the fly", "-")
    lora = sorted(p.name for p in (m / "artifacts/lora").glob("fold*")) if (m / "artifacts/lora").exists() else []
    item("artifacts/lora", "not needed", f"present: {lora}; no new LoRA generation in round 2 (§9)", "-")
    n_supp = len(list((m / "artifacts/supp/real").glob("L*.png"))) if (m / "artifacts/supp/real").exists() else 0
    item("artifacts/supp/real", "present" if n_supp == 45 else "MISSING", f"{n_supp} real lesion crops",
         "WP1 dossier contact sheet (H3)")
    return inv


def lock_versions() -> dict:
    p = repo_path("env", "requirements.lock.txt")
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith("# recorded:") and "==" in line:
                k, v = line.split(":", 1)[1].split("==", 1); out[k.strip().lower()] = v.strip() + " (recorded, not pip-pinned)"
            elif "==" in line and not line.startswith("#"):
                k, v = line.split("==", 1); out[k.strip().lower()] = v.strip() + " (pinned)"
            elif line.strip() and not line.startswith("#") and line.strip().lower() in ("diffusers", "peft"):
                out[line.strip().lower()] = "unpinned (round-1 version not logged)"
    return out


def write_inventory(mirror: Path, md_out: Path, json_out: Path) -> dict:
    inv = build_inventory(mirror)
    inv["time_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    inv["versions"] = lock_versions()
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(inv, indent=1, sort_keys=True))
    blocked = [i for i in inv["items"] if i["status"] == "MISSING"]
    failed = [c for c in inv["checks"] if not c["ok"]]
    L = ["# R2_INVENTORY.md — round-2 WP0 inventory of `mirror/`", "",
         f"Generated {inv['time_utc']} by `gla r2inventory` (machine-readable hashes: `configs/r2_inventory.json`).", "",
         f"**Summary:** {len(inv['items'])} artefact groups · MISSING (blocking): **{len(blocked)}** · "
         f"regenerate: {sum(i['status'] == 'regenerate' for i in inv['items'])} · checks failed: **{len(failed)}** "
         f"of {len(inv['checks'])} · files hashed: {len(inv['files'])}", "",
         "## Library versions (round 1, pinned for round 2)", "",
         "Source: `env/requirements.lock.txt` (created in round 2 from the round-1 VM logs / checkpoints, see the file header).", "",
         "| package | version |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(inv["versions"].items())]
    L += ["", "## Artefacts needed by PLAN_ROUND2 §4", "", "| artefact | status | detail | needed by |", "|---|---|---|---|"]
    L += [f"| `{i['name']}` | {i['status']} | {i['detail']} | {i['needed_by']} |" for i in inv["items"]]
    L += ["", "## Checks against manifests and results/ANALYSIS_LOCK", "", "| check | ok | detail |", "|---|---|---|"]
    L += [f"| {c['name']} | {'✅' if c['ok'] else '❌'} | {c['detail']} |" for c in inv["checks"]]
    L += ["", "## PNG directories (count, digest = sha256 over sorted `name sha256` lines)", "", "| dir | PNG | digest |", "|---|---|---|"]
    L += [f"| `{k}` | {v['n_png']} | `{v['digest'][:16]}` |" for k, v in sorted(inv["dirs"].items())]
    L += ["", "## File SHA-256", "", "| file | sha256 |", "|---|---|"]
    L += [f"| `{k}` | `{v}` |" for k, v in sorted(inv["files"].items())]
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(L) + "\n")
    return dict(blocked=[i["name"] for i in blocked], failed=[c["name"] for c in failed], n_files=len(inv["files"]))


def verify_against_inventory(root: Path, inv_json: Path, prefixes=("artifacts/synth", "runs", "preds", "cache/meta",
                                                                    "cache/splits")) -> dict:
    """VM side: re-hash uploaded artefacts under `root` (/content/gla) and compare with the laptop inventory."""
    inv = json.loads(Path(inv_json).read_text())
    bad, n = [], 0
    for rel, h in inv["files"].items():
        if not rel.startswith(prefixes):
            continue
        p = Path(root) / rel
        n += 1
        if not p.exists() or sha256(p) != h:
            bad.append(rel)
    for rel, d in inv["dirs"].items():
        if not rel.startswith(prefixes):
            continue
        p = Path(root) / rel
        n += 1
        if (dir_digest(p) if p.exists() else (0, "")) != (d["n_png"], d["digest"]):
            bad.append(rel + "/")
    return dict(n_checked=n, bad=bad, ok=not bad)
