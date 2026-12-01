#!/usr/bin/env python3
"""Build the Docker context for Maxcalibur's match stack on Linux (Arena experiment cards, sharded).

    python3 packages/arena/linux/context.py OUT_DIR

Copies only what a match game needs: the JS packages, the vendored Showdown (its
tracked sources, compiled dist, PRNG dependency and git objects with a synthetic
config, so verifyBuild() passes and no remotes, hooks or credentials leave), root
node_modules, the Python sources, the three runner scripts, pinned Foul Play, the
set prior, and the engine sources: the stock poke-engine 0.0.48 sdist plus the F72
and F74 patched source trees (their target/ folders excluded). No network, no
credentials, no artifacts beyond those named here.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SCRIPTS = ["arena-card.py", "match-fixed-2x-foul-play.py", "run-free-turn.py"]
FILES = ["package.json", "package-lock.json", "showdown.pin.json", "packages/external-benchmark/pin.json",
         "contracts/policy-reset-v1/external.json",
         "artifacts/reviews/f34-policy-reset/external-integration/randbats.json",
         "artifacts/reviews/f34-policy-reset/external-integration/randbats-license.txt"]
TREES = ["artifacts/external/foul-play", "contracts", "artifacts/reviews/f34-policy-reset/external-integration"]
ENGINES = {"stock": "artifacts/reviews/f38-teacher-compatibility/native-source/poke_engine-0.0.48.tar.gz",
           "f72": "artifacts/reviews/f72-search-profile-v1/build",
           "f74": "artifacts/reviews/f74-replay-policy-v1/build"}
SKIP = {"__pycache__", "target", ".pytest_cache", ".DS_Store"}


def copy_tree(src: Path, dst: Path, suffixes=None):
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if any(part in SKIP for part in rel.parts) or path.is_symlink() or not path.is_file():
            continue
        if suffixes and path.suffix not in suffixes:
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def main(out: Path):
    if out.exists():
        shutil.rmtree(out)
    payload = out / "payload"
    payload.mkdir(parents=True)
    copy_tree(ROOT / "packages", payload / "packages", {".mjs", ".js", ".json", ".cjs"})
    copy_tree(ROOT / "python", payload / "python", {".py", ".json"})
    copy_tree(ROOT / "node_modules", payload / "node_modules")
    for name in SCRIPTS:
        (payload / "scripts").mkdir(exist_ok=True)
        shutil.copy2(ROOT / "scripts" / name, payload / "scripts" / name)
    for name in FILES:
        (payload / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, payload / name)
    for name in TREES:
        copy_tree(ROOT / name, payload / name)
    vendor, vout = ROOT / "vendor/pokemon-showdown", payload / "vendor/pokemon-showdown"
    tracked = subprocess.check_output(["git", "-C", str(vendor), "ls-files", "-z"]).decode().split("\0")
    for name in filter(None, tracked):
        src = vendor / name
        if src.is_file() and not src.is_symlink():
            (vout / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, vout / name)
    for sub in ("dist", "node_modules/ts-chacha20"):
        copy_tree(vendor / sub, vout / sub)
    shutil.copy2(vendor / ".reference-build.json", vout / ".reference-build.json")
    git = vendor / ".git"
    for name in ("HEAD", "index", "shallow", "packed-refs"):
        if (git / name).exists():
            (vout / ".git").mkdir(parents=True, exist_ok=True)
            shutil.copy2(git / name, vout / ".git" / name)
    for sub in ("objects", "refs"):
        copy_tree(git / sub, vout / ".git" / sub)
    (vout / ".git/config").write_text("[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n"
                                      "\tlogallrefupdates = false\n")
    (vout / ".git/info").mkdir(parents=True, exist_ok=True)
    (vout / ".git/info/exclude").write_text("/.reference-build.json\n")
    engines = out / "engines"
    engines.mkdir()
    shutil.copy2(ROOT / ENGINES["stock"], engines / "poke_engine-0.0.48.tar.gz")
    for name in ("f72", "f74"):
        copy_tree(ROOT / ENGINES[name], engines / name)
        # pyproject.toml names readme.md; the file is README.md. The Dockerfile adds the lowercase copy
        # (on macOS's case-insensitive disk both names are the same file).
    for name in ("Dockerfile", "pin.py", "smoke.sh"):
        shutil.copy2(HERE / name, out / name)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(json.dumps({"context": str(out), "files": sum(1 for p in out.rglob("*") if p.is_file()),
                      "megabytes": round(size / 1e6, 1)}))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve())
