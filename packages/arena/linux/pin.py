"""Inside the image: install the F72/F74 engine builds where their workers look, and pin every compiled hash.

The macOS pins (packages/external-benchmark/pin.json, ENGINE_HASH in pokemon_battle_worker.py and
pokemon_tera_option.py) name Darwin binaries. This writes the Linux pin explicitly instead of silently
accepting a rebuild: LINUX_PIN.json records the new hashes beside the macOS ones, and this image's copies
of those three checks are pointed at the Linux builds. Foul Play's sources and the set prior keep their
original hashes and are still verified at run time.
"""
import hashlib
import json
import platform
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/maxcalibur")
SITE = next((ROOT / ".venv-f34-external/lib").glob("python3.*/site-packages"))
OVERLAYS = {"f72": ("artifacts/reviews/f72-search-profile-v1/candidate", "python/pokemon_battle_worker.py"),
            "f74": ("artifacts/reviews/f74-replay-policy-v1/candidate", "python/pokemon_tera_option.py")}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    record = {"arch": platform.machine(), "python": sys.version.split()[0], "libc": " ".join(platform.libc_ver()),
              "node": subprocess.check_output(["node", "--version"], text=True).strip(),
              "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(), "engines": {}}
    # stock engine (Foul Play's), installed into the bots' venv
    stock = sorted((SITE / "poke_engine").glob("poke_engine.cpython-*.so"))
    assert len(stock) == 1, stock
    pin_path = ROOT / "packages/external-benchmark/pin.json"
    pin = json.loads(pin_path.read_text())
    record["darwin_runtime_files"] = pin["poke_engine"]["runtime_files"]
    linux = {str(p.relative_to(ROOT)): sha(p) for p in (SITE / "poke_engine/__init__.py", stock[0])}
    pin["poke_engine"]["runtime_files"] = linux
    pin["poke_engine"]["linux_pin"] = "LINUX_PIN.json"
    pin_path.write_text(json.dumps(pin, indent=2) + "\n")
    record["engines"]["stock"] = linux
    # F72 and F74 builds, unpacked as the overlays their workers put first on sys.path
    for name, (overlay, module) in OVERLAYS.items():
        wheel = next(Path(f"/build/wheels/{name}").glob("poke_engine-*.whl"))
        target = ROOT / overlay
        with zipfile.ZipFile(wheel) as zf:
            for member in zf.namelist():
                if member.startswith("poke_engine/"):
                    zf.extract(member, target)
        so = next((target / "poke_engine").glob("poke_engine.cpython-*.so"))
        digest = sha(so)
        source = ROOT / module
        text = source.read_text()
        old = re.search(r'ENGINE_HASH = "([0-9a-f]{64})"', text).group(1)
        source.write_text(text.replace(old, digest))
        record["engines"][name] = {"file": str(so.relative_to(ROOT)), "sha256": digest, "darwin_sha256": old,
                                   "wheel": wheel.name, "worker": module}
    (ROOT / "LINUX_PIN.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
