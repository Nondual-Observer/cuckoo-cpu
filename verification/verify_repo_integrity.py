#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_repo_integrity.py
Offline integrity, SHA-256, security/purity, markdown-link, dash-purity (docs),
and LICENSE patent-reservation verifier for Nondual-Observer/cuckoo-cpu.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SUMS = REPO / "SHA256SUMS.txt"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    _require(SUMS.exists(), "Missing SHA256SUMS.txt")
    expected_map = {}
    for line in SUMS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split("  ", 1)
        expected_map[rel] = digest

    # 1. Verify all SHA-256 entries and ensure zero junk or >100MB files
    checked = 0
    for rel, expected in sorted(expected_map.items()):
        p = REPO / rel
        _require(p.exists(), f"Missing file in SHA256SUMS.txt: {rel}")
        got = sha256_file(p)
        _require(got == expected, f"SHA-256 mismatch for {rel}: expected {expected}, got {got}")
        checked += 1

    for p in sorted(REPO.rglob("*")):
        if ".git" in p.parts:
            continue
        if p.is_dir():
            _require(p.name != "__pycache__", f"Found __pycache__: {p.relative_to(REPO)}")
            _require(p.name not in (".build", ".swiftpm"), f"Found build cache dir: {p.relative_to(REPO)}")
            continue
        _require(not p.name.startswith("._"), f"Found AppleDouble junk: {p.relative_to(REPO)}")
        _require(p.name != ".DS_Store", f"Found .DS_Store: {p.relative_to(REPO)}")
        _require(p.stat().st_size < 100 * 1024 * 1024, f"File exceeds 100 MB: {p.relative_to(REPO)}")
        rel = str(p.relative_to(REPO))
        if rel != "SHA256SUMS.txt":
            _require(rel in expected_map, f"Unlisted file not in SHA256SUMS.txt: {rel}")

    # 2. Verify zero host path / internal leaks across all files, and zero em/en-dashes in docs
    host_prefix = "/" + "Users/"
    vol_prefix = "/" + "Volumes/"
    internal_re = re.compile(
        r"Antigravity|ROSPATENT_PACK|\[METH-|"
        r"\bDOT\.(AI1?|Math|Sheldon|Publish|Amy|ModelGuru|DrConn|Viz|OEIS|CharEditor|Assistent|C1|A)\b"
    )
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    text_checked = 0
    md_checked = 0
    for p in sorted(REPO.rglob("*")):
        if p.is_dir() or ".git" in p.parts or p.suffix in (".png", ".jpg", ".bin", ".sph"):
            continue
        txt = p.read_text(encoding="utf-8")
        rel = str(p.relative_to(REPO))
        text_checked += 1
        if p.name != "verify_repo_integrity.py":
            _require(host_prefix not in txt, f"Host path leak in {rel}")
            _require(vol_prefix not in txt, f"Volume path leak in {rel}")
            _require(not internal_re.search(txt), f"Internal marker leak in {rel}")
            _require("@gmail.com" not in txt and "@yandex." not in txt, f"Email leak in {rel}")
        if p.suffix in (".md", ".cff") or p.name == "LICENSE":
            _require("\u2014" not in txt, f"Em-dash found in {rel}")
            bad_en = re.search(r"(?<!\d )\u2013|\u2013(?! \d)", txt)
            _require(bad_en is None, f"En-dash outside numeric range found in {rel}")
        if p.suffix == ".md":
            md_checked += 1
            for m in link_re.finditer(txt):
                target = m.group(1).strip()
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                target_path = target.split("#", 1)[0]
                if not target_path:
                    continue
                resolved = (p.parent / target_path).resolve()
                _require(resolved.exists(), f"Broken relative link in {rel}: {target}")

    # 3. Verify LICENSE patent lock & CITATION URL consistency
    lic_txt = (REPO / "LICENSE").read_text(encoding="utf-8")
    _require("No patent license is granted for commercial use." in lic_txt, "Missing patent reservation in LICENSE")
    cit_txt = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    _require("https://github.com/Nondual-Observer/cuckoo-cpu" in cit_txt, "CITATION.cff repo URL mismatch")
    _require("https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU" in cit_txt, "CITATION.cff HF URL missing")

    # 4. Validate JSON benchmarks and configs
    for jf in sorted(REPO.rglob("*.json")):
        json.loads(jf.read_text(encoding="utf-8"))

    # 5. Syntax-check Python scripts cleanly (zero __pycache__)
    py_files = sorted(REPO.rglob("*.py"))
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, pyf in enumerate(py_files):
            py_compile.compile(str(pyf), cfile=str(Path(tmpdir) / f"check_{i}.pyc"), doraise=True)

    print(
        f"[PASS] Verified {checked} SHA-256 checksums, {text_checked} text files "
        f"({md_checked} markdown docs, 0 broken links, 0 doc em/en dashes, 0 leaks, 0 junk), "
        f"all JSON configs/benchmarks, LICENSE patent lock, and CITATION URL parity!"
    )


if __name__ == "__main__":
    main()
