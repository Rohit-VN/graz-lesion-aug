"""`gla data all`: download -> unzip -> inspect -> parse -> convert. Idempotent (DONE markers)."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

from gla.utils.config import P, repo_path
from gla.utils.io import write_parquet, write_text
from gla.utils.manifest import Manifest

FILES = {"dataset_csv": "dataset.csv", "folder_structure": "folder_structure.zip", "images_part1": "images_part1.zip",
         "images_part2": "images_part2.zip", "images_part3": "images_part3.zip", "images_part4": "images_part4.zip"}


def sh(cmd: str) -> str:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def download(cfg) -> None:
    raw = P(cfg, "raw_dir"); raw.mkdir(parents=True, exist_ok=True)
    procs = []
    for key, name in FILES.items():
        f = raw / name; spec = cfg.data.files[key]
        if f.exists() and f.stat().st_size == int(spec.bytes):
            continue
        procs.append(subprocess.Popen(["wget", "-q", "-c", "-O", str(f), spec.url]))
    for p in procs:
        p.wait()
    for key, name in FILES.items():
        f = raw / name
        assert f.exists() and f.stat().st_size == int(cfg.data.files[key].bytes), f"size mismatch {f}"
    print("download ok", flush=True)


def unzip(cfg) -> None:
    raw = P(cfg, "raw_dir")
    if (raw / "UNZIP_DONE").exists():
        return
    (raw / "fs").mkdir(exist_ok=True); (raw / "images").mkdir(exist_ok=True)
    sh(f"cd {raw} && unzip -q -o folder_structure.zip -d fs")
    sh(f"cd {raw} && for i in 1 2 3 4; do unzip -q -n images_part$i.zip -d images & done; wait")
    (raw / "UNZIP_DONE").write_text(time.strftime("%c"))
    print("unzip ok", flush=True)


def inspect(cfg) -> None:
    raw = P(cfg, "raw_dir"); out = P(cfg, "results_dir", "reports", "00_structure.txt")
    txt = sh(f"cd {raw} && cat fs/yolov5/meta.yaml; echo; head -3 dataset.csv; echo; "
             f"f=$(grep -l bonelesion fs/supervisely/wrist/ann/*.json | head -1); echo $f; head -c 1500 $f; echo; "
             f"ls fs/supervisely/wrist/ann | wc -l; ls images | wc -l")
    write_text(out, txt)


def parse_and_convert(cfg, limit: int | None = None) -> None:
    from gla.data.convert import convert_all
    from gla.data.parse import parse_all
    meta = P(cfg, "cache_dir", "meta"); meta.mkdir(parents=True, exist_ok=True)
    if (meta / "DONE").exists():
        print("meta DONE, skip", flush=True); return
    man = Manifest(meta, "data", cfg)
    img, les, rep = parse_all(P(cfg, "raw_dir"), cfg.data.target_class)
    stems = img.filestem.tolist()[: limit or None]
    conv = convert_all(P(cfg, "raw_dir", "images"), stems, P(cfg, "cache_dir", "native8"),
                       P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}"), cfg.data.cache_long_side,
                       tuple(cfg.data.window_percentiles))
    assert "error" not in conv.columns or conv.error.isna().all(), conv[conv.get("error").notna()]
    img = img.merge(conv[["filestem", "native_h", "native_w", "scale1024", "bitdepth"]], on="filestem", how="left")
    if limit is None:
        bad = (img.native_h != img.height) | (img.native_w != img.width)
        rep.append(f"size mismatch json vs png: {int(bad.sum())}")
    write_parquet(meta / "images.parquet", img)
    write_parquet(meta / "lesions.parquet", les)
    write_text(meta / "parse_report.txt", "\n".join(rep))
    man.add(n_images=len(img), n_lesions=len(les), report=rep).write()
    if limit is None:
        (meta / "DONE").write_text("ok")
    print("\n".join(rep), flush=True)


def data_all(cfg, limit=None) -> None:
    download(cfg); unzip(cfg); inspect(cfg); parse_and_convert(cfg, limit)
