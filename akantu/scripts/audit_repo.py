"""Audit y'ububiko (READ-ONLY): ntihindura, ntisiba, ntiyandika dosiye mu bubiko.

Koresha ku muzi wa repo:  python -m akantu.scripts.audit_repo
"""
import importlib
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # ntitwandike __pycache__ muri megatron/ mu gihe cy'import
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OWNED = ("akantu/", "tests/", "configs/", "docker/", "docs/")
counts = {"OK": 0, "MISSING": 0, "WARN": 0, "INFO": 0}


def rec(status: str, msg: str) -> None:
    counts[status] += 1
    print(f"  [{status:<7}] {msg}")


def section(title: str) -> None:
    print(f"\n== {title} ==")


def check(rel: str, required: bool = True) -> bool:
    p = ROOT / rel
    if p.exists():
        size = "" if p.is_dir() else f" ({p.stat().st_size:,} bytes)"
        rec("OK", rel + size)
        return True
    rec("MISSING" if required else "INFO", f"{rel} ntibonetse")
    return False


def git(*args):
    # --no-optional-locks: git ntiyandika muri .git/index
    # core.autocrlf/filemode: birinda "impinduka z'ibinyoma" ziterwa na Windows + Docker
    cmd = ["git", "--no-optional-locks", "-c", f"safe.directory={ROOT}",
           "-c", "core.autocrlf=true", "-c", "core.filemode=false", "-C", str(ROOT), *args]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return r.returncode, r.stdout.strip()
    except Exception as e:
        return 1, str(e)


def try_import(name: str):
    try:
        m = importlib.import_module(name)
        return True, getattr(m, "__version__", "")
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:80]}"


def audit_nvidia() -> None:
    section("A. NVIDIA Megatron-LM (bigomba kuguma uko biri)")
    for rel in ("megatron", "megatron/core", "megatron/training", "pretrain_gpt.py",
                "tools/preprocess_data.py", "examples", "LICENSE", "pyproject.toml"):
        check(rel)


def audit_akantu() -> None:
    section("B. Akantu code na tests")
    for rel in ("akantu/models/config.py", "akantu/models/embeddings.py",
                "akantu/models/attention.py", "akantu/models/transformer.py",
                "akantu/models/model.py", "akantu/tokenizer/special_tokens.py",
                "akantu/tokenizer/tokenizer.py", "akantu/tokenizer/vocabulary.py",
                "akantu/tokenizer/train_tokenizer.py", "akantu/data/collect.py",
                "akantu/data/clean.py", "akantu/data/deduplicate.py",
                "akantu/data/validate.py", "akantu/data/prepare.py",
                "akantu/data/dataset_loader.py", "configs/model/tiny.yaml",
                "tests/test_config.py", "tests/test_tokenizer.py",
                "tests/test_data.py", "tests/test_model.py"):
        check(rel)
    stubs = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "akantu").rglob("*.py")
                   if p.stat().st_size == 0 and p.name != "__init__.py")
    rec("INFO", f"dosiye zirimo ubusa (stubs z'ibyiciro bitaraza): {len(stubs)}")
    for s in stubs[:12]:
        rec("INFO", f"  stub: {s}")
    for rel in ("akantu/training/trainer.py", "akantu/training/pretrain.py"):
        p = ROOT / rel
        state = "ifite code" if p.exists() and p.stat().st_size > 0 else "ni ubusa/ntiriho"
        rec("INFO", f"{rel}: {state}")


def audit_artifacts() -> None:
    section("C. Data na tokenizer (ntibigomba gusibwa)")
    check("akantu/tokenizer/akantu.model")
    check("akantu/tokenizer/akantu.vocab", required=False)
    check("akantu/data/synthetic/train.jsonl")
    check("akantu/data/synthetic/valid.jsonl")
    check("akantu/data/megatron/train.jsonl")
    check("akantu/data/megatron/valid.jsonl")
    for rel in ("train.bin", "val.bin", "meta.json"):
        check(f"akantu/data/processed/{rel}", required=False)


def audit_docker() -> None:
    section("D. Docker")
    for rel in ("docker/Dockerfile.cpu", "docker/Dockerfile.gpu",
                "docker/requirements-cpu.txt", ".dockerignore"):
        check(rel)


def audit_checkpoints() -> None:
    section("E. Checkpoints")
    root = ROOT / "checkpoints"
    if not root.is_dir():
        rec("INFO", "nta bubiko 'checkpoints/' buriho (nta training yakozwe muri repo)")
        return
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = list(d.glob("*.pt"))
        mb = sum(f.stat().st_size for f in files) / 1e6
        rec("INFO", f"checkpoints/{d.name}: {len(files)} .pt, {mb:.1f} MB")


def audit_env() -> None:
    section("F. Environment")
    for mod in ("torch", "sentencepiece", "yaml", "numpy"):
        ok, info = try_import(mod)
        rec("OK" if ok else "WARN", f"{mod} {info}")
    for mod in ("akantu.models.model", "akantu.tokenizer.tokenizer", "akantu.data.dataset_loader"):
        ok, info = try_import(mod)
        rec("OK" if ok else "WARN", f"import {mod}" + ("" if ok else f" -> {info}"))
    ok, info = try_import("megatron.core")
    rec("OK" if ok else "INFO",
        "import megatron.core" if ok else
        f"megatron.core ntiyashyizweho/ntikora hano -> {info} (ni ibisanzwe muri CPU container)")


def audit_git() -> None:
    section("G. Git: Akantu vs NVIDIA")
    code, branch = git("rev-parse", "--abbrev-ref", "HEAD")
    if code != 0:
        rec("WARN", "git ntabasha gusoma repo (git ntishyizweho cyangwa .git ntiriho)")
        return
    rec("INFO", f"branch: {branch}")
    _, remotes = git("remote", "-v")
    fetch = sorted({l.replace(" (fetch)", "") for l in remotes.splitlines() if "(fetch)" in l})
    for l in fetch:
        rec("INFO", f"remote: {l}")
    if not any(l.startswith("upstream") for l in fetch):
        rec("WARN", "remote 'upstream' ntiriho: git remote add upstream "
                    "https://github.com/NVIDIA/Megatron-LM.git")
    _, st = git("status", "--porcelain")
    rec("INFO", f"impinduka zitarakorerwa commit: {len([l for l in st.splitlines() if l.strip()])}")
    _, log = git("log", "--oneline", "-n", "5")
    for l in log.splitlines():
        rec("INFO", f"commit: {l}")

    base_ref = next((r for r in ("upstream/main", "origin/main")
                     if git("rev-parse", "--verify", "--quiet", r)[0] == 0), None)
    if not base_ref:
        rec("WARN", "nta base ya NVIDIA iboneka (upstream/main cyangwa origin/main)")
        return
    code, base = git("merge-base", "HEAD", base_ref)
    if code != 0 or not base:
        rec("WARN", f"merge-base na {base_ref} ntibonetse")
        return
    rec("INFO", f"base yo kugereranya: {base_ref} ({base[:8]})")

    _, tracked = git("diff", "--name-status", base)
    _, untracked = git("ls-files", "--others", "--exclude-standard")
    changes = []
    for l in tracked.splitlines():
        parts = l.split("\t")
        if len(parts) >= 2:
            changes.append((parts[0], parts[-1]))
    changes += [("??", f) for f in untracked.splitlines() if f.strip()]

    outside = [(s, f) for s, f in changes if not f.startswith(OWNED)]
    mega = [(s, f) for s, f in outside if f.startswith(("megatron/", "megatron_core/"))]
    others = [(s, f) for s, f in outside if (s, f) not in mega]
    rec("OK" if not mega else "WARN",
        f"dosiye za megatron/ zahinduwe ugereranyije na {base_ref}: {len(mega)}")
    for s, f in mega[:20]:
        rec("WARN", f"{s} {f}")
    rec("INFO", f"izindi dosiye zo hanze y'Akantu zahinduwe/ziyongereyeho: {len(others)}")
    for s, f in others[:20]:
        rec("INFO", f"{s} {f}")


def main() -> None:
    print(f"Akantu repo audit (READ-ONLY)\nROOT = {ROOT}")
    for fn in (audit_nvidia, audit_akantu, audit_artifacts, audit_docker,
               audit_checkpoints, audit_env, audit_git):
        fn()
    section("SUMMARY")
    print("  " + "  ".join(f"{k}={v}" for k, v in counts.items()))
    print("  Nta dosiye yahinduwe n'iyi audit.")


if __name__ == "__main__":
    main()
