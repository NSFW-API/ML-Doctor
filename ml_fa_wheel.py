#!/usr/bin/env python3
"""
ML Doctor — FlashAttention Wheel Finder/Installer (one command)
===============================================================

This utility detects your current Python/Torch/CUDA/ABI environment,
finds the best-matching **prebuilt FlashAttention wheel** from GitHub releases,
and optionally installs it into *this* Python environment.

Alignment with ml-doctor:
- One-command, zero required flags.
- Clear console progress + timestamped artifacts folder.
- Dry-run by default; explicit opt-in to install.
- Never mutates conda/torch versions; installs wheel with --no-deps.

Usage
-----
  # Dry run: detect, search, recommend (no changes)
  python ml_fa_wheel.py

  # Specify a FlashAttention version (e.g., 2.8.3) — still dry run
  python ml_fa_wheel.py --fa 2.8.3

  # Install the recommended wheel
  python ml_fa_wheel.py --install

  # Environment variable alternatives
  ML_FA_VERSION=2.8.3 ML_FA_INSTALL=1 python ml_fa_wheel.py

Outputs
-------
./ml_doctor_fa_<timestamp>/
  - wheel_report.json     : environment, search results, and the recommendation
  - install.sh            : reviewable command to install the selected wheel
  - console_summary.txt   : what the tool printed

Notes
-----
- Official wheels are in Dao-AILab/flash-attention releases.
- A community fallback repo is queried when needed.
- If no exact match exists (e.g., new Torch minor or nightlies), the tool
  shows closest candidates and provides safe source-build instructions.
"""

from __future__ import annotations
import argparse, json, os, platform, re, shlex, subprocess, sys, time, urllib.request, urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

OFFICIAL_REPO = "Dao-AILab/flash-attention"
COMMUNITY_REPO = "mjun0812/flash-attention-prebuild-wheels"

# -----------------------------
# Utils
# -----------------------------

def now() -> str:
    return time.strftime("%Y-%m-%d_%H%M%S")

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def write_text(path: Path, s: str) -> None:
    path.write_text(s, encoding="utf-8")

def run(cmd: str, timeout: int = 60) -> str:
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    except subprocess.CalledProcessError as e:
        return f"ERR({e.returncode}): {e.output}"
    except Exception as e:
        return f"ERR: {e}"

# -----------------------------
# Environment detection
# -----------------------------

@dataclass
class Env:
    py_tag: str         # cp311
    abi_tag: str        # cp311
    plat_tag: str       # linux_x86_64
    torch_version: str  # 2.7.1+cu126, 2.8.0.dev..., etc.
    torch_major: int
    torch_minor: int
    torch_cuda: str     # 12.6, 12.8, etc.
    cxx11abi: Optional[bool]
    cuda_major: Optional[int]
    cuda_minor: Optional[int]

def detect_env() -> Env:
    # Python tags
    py = sys.version_info
    py_tag = f"cp{py.major}{py.minor}"
    abi_tag = py_tag

    # Platform tag (focus on Linux wheels)
    if sys.platform.startswith("linux"):
        arch = platform.machine().lower()
        plat_tag = "linux_x86_64" if arch in ("x86_64","amd64") else f"linux_{arch}"
    elif sys.platform == "win32":
        plat_tag = "win_amd64"
    elif sys.platform == "darwin":
        plat_tag = "macosx_"
    else:
        plat_tag = sys.platform

    # Torch info
    try:
        import torch
    except Exception as e:
        print("ERROR: Could not import torch. Install PyTorch first.", file=sys.stderr)
        sys.exit(1)

    tver = torch.__version__
    m = re.search(r"(\\d+)\\.(\\d+)", tver)
    tmaj, tmin = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    tcuda = getattr(torch.version, "cuda", None) or ""
    cxx11abi = getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", None)
    if isinstance(cxx11abi, int):
        cxx11abi = bool(cxx11abi)

    cmaj = cmin = None
    if tcuda and re.match(r"^\\d+\\.\\d+$", tcuda):
        cmaj, cmin = [int(x) for x in tcuda.split(".")]

    return Env(py_tag, abi_tag, plat_tag, tver, tmaj, tmin, tcuda, cxx11abi, cmaj, cmin)

# -----------------------------
# GitHub API
# -----------------------------

def gh_get(url: str, token: Optional[str]=None) -> Any:
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "ml-doctor-fa/1.0",
        **({"Authorization": f"Bearer {token}"} if token else {}),
    })
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8", "replace"))

def pick_release(repo: str, fa_version: Optional[str], token: Optional[str]) -> Dict[str, Any]:
    if fa_version and fa_version.lower() not in ("latest",""):
        tag = fa_version if fa_version.startswith("v") else f"v{fa_version}"
        url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    else:
        url = f"https://api.github.com/repos/{repo}/releases/latest"
    return gh_get(url, token)

def get_assets(repo: str, fa_version: Optional[str], token: Optional[str]) -> List[Dict[str,Any]]:
    try:
        rel = pick_release(repo, fa_version, token)
        return [{"name": a.get("name",""), "browser_download_url": a.get("browser_download_url","")} for a in rel.get("assets", [])]
    except urllib.error.HTTPError:
        return []
    except Exception:
        return []

# -----------------------------
# Ranking
# -----------------------------

def rank_assets(assets: List[Dict[str,Any]], env: Env) -> List[Dict[str,Any]]:
    out = []
    cp = f"{env.py_tag}-{env.abi_tag}"
    plat = env.plat_tag
    abi_str = None if env.cxx11abi is None else ("TRUE" if env.cxx11abi else "FALSE")
    torch_minor_str = f"torch{env.torch_major}.{env.torch_minor}"
    cuda_mm = f"{env.cuda_major}{env.cuda_minor}" if (env.cuda_major is not None and env.cuda_minor is not None) else None
    cuda_opts = []
    if env.cuda_major is not None:
        cuda_opts.append(f"cu{env.cuda_major}")  # cu12
    if cuda_mm:
        cuda_opts.append(f"cu{cuda_mm}")        # cu128

    for a in assets:
        name = a.get("name","")
        url = a.get("browser_download_url","")
        if not name.endswith(".whl"):
            continue
        if plat not in name or cp not in name:
            continue
        if not name.startswith("flash_attn-"):
            continue
        score = 0
        # Torch minor exact
        if torch_minor_str in name:
            score += 100
        else:
            m = re.search(r"torch(\\d+)\\.(\\d+)", name)
            if m:
                tmaj, tmin = int(m.group(1)), int(m.group(2))
                if tmaj == env.torch_major:
                    dist = abs(tmin - env.torch_minor)
                    score += max(0, 40 - 15*dist)
        # CUDA
        if any(x in name for x in cuda_opts):
            score += 60
        elif "cu12" in name and env.cuda_major == 12:
            score += 40
        # ABI
        if abi_str and f"cxx11abi{abi_str}" in name:
            score += 50
        # Python tag exactness
        if env.py_tag in name and env.abi_tag in name:
            score += 30
        out.append({"name": name, "url": url, "score": score})
    out.sort(key=lambda x: x["score"], reverse=True)
    return out

# -----------------------------
# Recommend + Install
# -----------------------------

def recommend(env: Env, official_assets: List[Dict[str,Any]], community_assets: List[Dict[str,Any]]) -> Dict[str,Any]:
    ranked_official = rank_assets(official_assets, env)
    ranked_comm = rank_assets(community_assets, env)

    best = None
    source = None
    reasons = []
    if ranked_official and ranked_official[0]["score"] >= 160:
        best = ranked_official[0]; source = "official"
    elif ranked_official:
        reasons.append("No exact official match; showing closest official candidates.")
    if not best and ranked_comm and ranked_comm[0]["score"] >= 160:
        best = ranked_comm[0]; source = "community"
    elif not best and ranked_comm:
        reasons.append("No exact community match; showing closest community candidates.")

    return {
        "env": env.__dict__,
        "best": best,
        "source": source,
        "reasons": reasons,
        "top_official": ranked_official[:10],
        "top_community": ranked_comm[:10],
    }

def pip_install(wheel_url: str) -> int:
    cmd = f"{shlex.quote(sys.executable)} -m pip install --no-deps --upgrade {shlex.quote(wheel_url)}"
    print(f"\n→ Installing with: {cmd}\n")
    try:
        return subprocess.call(cmd, shell=True)
    except KeyboardInterrupt:
        return 130

# -----------------------------
# Main (one command)
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="Find (and optionally install) a prebuilt FlashAttention wheel matching your current environment.")
    ap.add_argument("--fa", default=os.environ.get("ML_FA_VERSION","latest"), help="FlashAttention version tag (e.g., 2.8.3 or 'latest')")
    ap.add_argument("--install", action="store_true", default=bool(int(os.environ.get("ML_FA_INSTALL","0") or "0")), help="Install the recommended wheel into this env")
    ap.add_argument("--official-only", action="store_true", default=bool(int(os.environ.get("ML_FA_OFFICIAL_ONLY","0") or "0")), help="Only search the official repo")
    args = ap.parse_args()

    out_dir = Path(f"./ml_doctor_fa_{now()}").resolve()
    ensure_dir(out_dir)
    console_lines = []
    def clog(s: str):
        print(s, flush=True); console_lines.append(s)

    clog("== ml-fa-wheel: detecting environment ==")
    env = detect_env()
    clog(f".. Python={env.py_tag}  Platform={env.plat_tag}")
    clog(f".. Torch={env.torch_version} (torch.version.cuda={env.torch_cuda})  CXX11ABI={env.cxx11abi}")

    # Fetch assets
    token = os.environ.get("GITHUB_TOKEN")
    clog("== ml-fa-wheel: querying releases ==")
    try:
        official_assets = get_assets(OFFICIAL_REPO, args.fa, token)
        clog(f".. official assets: {len(official_assets)}")
    except Exception as e:
        official_assets = []
        clog(f".. official query failed: {e}")
    community_assets = []
    if not args.official_only:
        try:
            community_assets = get_assets(COMMUNITY_REPO, args.fa, token)
            clog(f".. community assets: {len(community_assets)}")
        except Exception as e:
            clog(f".. community query failed: {e}")

    # Recommend
    rec = recommend(env, official_assets, community_assets)
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fa_version": args.fa,
        "official_repo": OFFICIAL_REPO,
        "community_repo": COMMUNITY_REPO,
        "sources": {
            "official_assets_count": len(official_assets),
            "community_assets_count": len(community_assets),
        },
        "recommendation": rec,
    }
    write_json(out_dir / "wheel_report.json", report)

    best = rec.get("best")
    if best:
        url = best["url"]; name = best["name"]
        clog("== ml-fa-wheel: recommendation ==")
        clog(f"  name: {name}")
        clog(f"  url : {url}")
        clog(f"  src : {rec.get('source')}")
        # Write install plan
        inst_lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "echo 'Installing FlashAttention wheel (no deps) into current Python env'",
            f"{shlex.quote(sys.executable)} -m pip install --no-deps --upgrade {shlex.quote(url)}",
            "python - <<'PY'",
            "import importlib, sys",
            "try:",
            "    importlib.invalidate_caches()",
            "    m = __import__('flash_attn')",
            "    print('flash_attn imported OK:', getattr(m, '__version__', 'unknown'))",
            "except Exception as e:",
            "    print('WARNING: flash_attn import failed after install:', e, file=sys.stderr)",
            "PY",
            ""
        ]
        install_sh = out_dir / "install.sh"
        write_text(install_sh, "\\n".join(inst_lines))
        os.chmod(install_sh, 0o755)
        clog(f".. wrote installer: {install_sh}")

        if args.install:
            rc = pip_install(url)
            if rc == 0:
                clog(".. install completed")
            else:
                clog(f".. install exited with code {rc}")

    else:
        clog("== ml-fa-wheel: no exact wheel found for this environment ==")
        for r in rec.get("reasons", []):
            clog(f"  - {r}")
        # Show top candidates
        toff = rec.get("top_official", [])
        tcom = rec.get("top_community", [])
        if toff:
            clog("  Closest official candidates:")
            for x in toff[:5]:
                clog(f"    - {x['name']} (score {x['score']})")
        if tcom:
            clog("  Closest community candidates:")
            for x in tcom[:5]:
                clog(f"    - {x['name']} (score {x['score']})")
        # Fallback guidance
        fallback = [
            "",
            "Fallback options:",
            "  1) Build from source (binds exactly to your torch):",
            "     pip install -U pip setuptools wheel packaging ninja cmake",
            "     export NVCC_THREADS=2 MAX_JOBS=2 TORCH_CUDA_ARCH_LIST='12.0'   # example for Blackwell",
            "     pip install -v --no-build-isolation --no-cache-dir flash-attn",
            "  2) Pin torch to a minor that has prebuilt wheels (e.g., torch 2.5 + cu12), then rerun.",
            "  3) Try another FA version:  ML_FA_VERSION=2.8.3 python ml_fa_wheel.py",
            "",
        ]
        write_text(out_dir / "INSTALL_FALLBACK.txt", "\\n".join(fallback))

    # Save console
    write_text(out_dir / "console_summary.txt", "\\n".join(console_lines))
    clog("")
    clog("Artifacts:")
    clog(f" - {out_dir/'wheel_report.json'}")
    if (out_dir/'install.sh').exists():
        clog(f" - {out_dir/'install.sh'}")
    if (out_dir/'INSTALL_FALLBACK.txt').exists():
        clog(f" - {out_dir/'INSTALL_FALLBACK.txt'}")
    clog(f" - {out_dir/'console_summary.txt'}")
    clog("")
    clog("Done.")

if __name__ == "__main__":
    main()
