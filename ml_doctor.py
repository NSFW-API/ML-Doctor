#!/usr/bin/env python3
"""
ml-doctor (one command, zero flags)
====================================

Run it once. It probes your CUDA/PyTorch environment, checks compat,
does online lookups if possible, optionally uses an LLM if OPENAI_API_KEY is set,
and writes a fix plan you can review and run.

Usage:
  python ml_doctor.py

Outputs (in ./ml_doctor_<timestamp>/):
  - facts.json            : full probe (read-only)
  - report.json           : checks + online notes + actions
  - fix_plan.sh           : reviewable remediation steps
  - flashattn_check.json  : ABI/ldd analysis if flash-attn is installed
  - console_summary.txt   : same as stdout

Design:
  - No CLI flags. It adapts automatically.
  - Network lookups only if connectivity is available.
  - LLM summarization only if OPENAI_API_KEY is set and openai client is importable.
  - Never mutates your environment (read-only), except it creates the output dir/files.
"""

from __future__ import annotations
import json, os, re, shlex, shutil, subprocess, sys, time, platform
from pathlib import Path
from typing import Any, Dict, List, Optional

# -----------------------------
# Utilities
# -----------------------------

def now() -> str:
    return time.strftime("%Y-%m-%d_%H%M%S")

def run(cmd: str, timeout: int = 60) -> str:
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    except subprocess.CalledProcessError as e:
        return f"ERR({e.returncode}): {e.output}"
    except Exception as e:
        return f"ERR: {e}"

def which(x: str) -> Optional[str]:
    return shutil.which(x)

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def write_text(path: Path, s: str) -> None:
    path.write_text(s, encoding="utf-8")

def parse_version_tuple(s: str) -> tuple:
    m = re.search(r'(\d+)\.(\d+)\.(\d+)', s)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m2 = re.search(r'(\d+)\.(\d+)', s)
    return (int(m2.group(1)), int(m2.group(2)), 0) if m2 else (0,0,0)

def parse_smi_driver(s: str) -> str:
    m = re.search(r"Driver Version:\s*([0-9.]+)", s)
    return m.group(1) if m else ""

def parse_smi_cuda_max(s: str) -> str:
    m = re.search(r"CUDA Version:\s*([0-9.]+)", s)
    return m.group(1) if m else ""

def parse_nvcc_version(s: str) -> str:
    m = re.search(r"release\s+([0-9.]+)", s)
    return m.group(1) if m else ""

def parse_ldd_undefined(s: str) -> List[str]:
    out = []
    for line in s.splitlines():
        if "undefined symbol" in line or "not found" in line:
            out.append(line.strip())
    return out

def can_reach(url: str, timeout: int = 4) -> bool:
    """Fast HEAD with curl if present; else Python urllib."""
    if which("curl"):
        out = run(f"curl -I -sS --max-time {timeout} {shlex.quote(url)}")
        return out.strip().startswith("HTTP/")
    try:
        import urllib.request
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return True
    except Exception:
        return False

# -----------------------------
# Probe (read-only)
# -----------------------------

def probe(out_dir: Path) -> Dict[str, Any]:
    facts: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": platform.node(),
    }

    # OS / kernel / glibc
    facts["os"] = {
        "uname": run("uname -a"),
        "os_release": run("cat /etc/os-release"),
        "glibc_ldd": run("ldd --version | head -n1"),
    }

    # Toolchain
    facts["toolchain"] = {
        "gcc": run("gcc --version | head -n1"),
        "gpp": run("g++ --version | head -n1"),
        "clang": run("clang --version | head -n1"),
        "cmake": run("cmake --version | head -n1"),
        "ninja": run("ninja --version"),
        "make": run("make --version | head -n1"),
    }

    # Env
    facts["env"] = {
        "PATH": os.environ.get("PATH",""),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH",""),
        "CUDA_HOME": os.environ.get("CUDA_HOME",""),
        "CUDA_PATH": os.environ.get("CUDA_PATH",""),
        "TORCH_EXTENSIONS_DIR": os.environ.get("TORCH_EXTENSIONS_DIR",""),
        "VIRTUAL_ENV": os.environ.get("VIRTUAL_ENV",""),
        "CONDA_PREFIX": os.environ.get("CONDA_PREFIX",""),
    }

    # NVIDIA / CUDA
    smi = run("nvidia-smi")
    facts["nvidia"] = {
        "smi": smi,
        "smi_L": run("nvidia-smi -L"),
        "driver_version": parse_smi_driver(smi),
        "cuda_max_by_driver": parse_smi_cuda_max(smi),
    }
    write_text(out_dir / "nvidia-smi.xml", run("nvidia-smi -q -x"))

    facts["cuda"] = {
        "usr_local": run("ls -l /usr/local | grep -E 'cuda($|-)' || true"),
        "nvcc_which": which("nvcc") or "",
        "nvcc_version": parse_nvcc_version(run("nvcc --version")) if which("nvcc") else "",
        "ldconfig_cuda": run("ldconfig -p 2>/dev/null | egrep 'libcuda|libcudart|libcublas|libcudnn' || true"),
    }

    # Python / pip
    py_info = run("python3 - <<'PY'\nimport sys,site,os\nprint('exe:',sys.executable)\nprint('version:',sys.version)\nprint('base_prefix:',sys.base_prefix)\nprint('prefix:',sys.prefix)\nprint('VIRTUAL_ENV:',os.environ.get('VIRTUAL_ENV'))\nprint('CONDA_PREFIX:',os.environ.get('CONDA_PREFIX'))\nprint('sitepackages:',getattr(site,'getsitepackages',lambda:[])())\nPY")
    facts["python"] = {
        "which_python3": shutil.which("python3") or "",
        "python3_V": run("python3 -V"),
        "pip_which": shutil.which("pip") or "",
        "pip_V": run("pip --version"),
        "detail": py_info,
    }
    facts["pip_freeze"] = run("python3 -m pip list --format=freeze || pip list --format=freeze")

    # Torch
    torch_collect_env = run("python3 -m torch.utils.collect_env")
    torch_quick = run("python3 - <<'PY'\nimport torch\ntry:\n print('torch.__version__=',torch.__version__)\n print('torch.version.cuda=',getattr(torch.version,'cuda',None))\n print('cuda_available=',torch.cuda.is_available())\n if torch.cuda.is_available():\n  print('device_count=',torch.cuda.device_count())\n  print('name[0]=',torch.cuda.get_device_name(0))\n  p=torch.cuda.get_device_properties(0)\n  print('compute_capability=',f\"{p.major}.{p.minor}\")\n  import os\n  try:\n   print('cudnn.version=',torch.backends.cudnn.version())\n  except Exception as e:\n   print('cudnn.version err=',e)\nexcept Exception as e:\n print('torch import failed:',e)\nPY")
    facts["torch"] = {"collect_env": torch_collect_env, "quick": torch_quick}

    # Torch cache
    cache_dir = os.environ.get("TORCH_EXTENSIONS_DIR", os.path.expanduser("~/.cache/torch_extensions"))
    facts["torch_extensions"] = {
        "dir": cache_dir,
        "ls": run(f"find {shlex.quote(cache_dir)} -maxdepth 2 -type d -printf '%TY-%Tm-%Td %TH:%TM %p\\n' | sort 2>/dev/null || true"),
    }

    # flash-attn .so path (no import)
    facts["flashattn"] = {
        "locate": run("python3 - <<'PY'\nimport importlib.util\nfor name in ('flash_attn_2_cuda','flash_attn'):\n s=importlib.util.find_spec(name)\n if s and s.origin:\n  print(name,'->',s.origin)\nPY")
    }

    write_json(out_dir / "facts.json", facts)
    return facts

# -----------------------------
# Checks
# -----------------------------

def parse_torch_quick(quick: str) -> Dict[str,str]:
    d = {}
    for line in quick.splitlines():
        if '=' in line:
            k,v = line.split('=',1)
            d[k.strip()] = v.strip()
    return d

def check_driver_vs_torch_cuda(facts: Dict[str,Any]) -> Dict[str,Any]:
    cuda_max = facts.get("nvidia",{}).get("cuda_max_by_driver","")
    torch_cuda = parse_torch_quick(facts.get("torch",{}).get("quick","")).get("torch.version.cuda","")
    status, msg = "info", "Unable to compare."
    try:
        if not torch_cuda or torch_cuda=="None":
            status = "warn"; msg = "PyTorch reports no CUDA runtime (CPU-only build?)."
        else:
            drv = tuple(int(x) for x in cuda_max.split('.')[:2]) if cuda_max else (0,0)
            trt = tuple(int(x) for x in torch_cuda.split('.')[:2])
            if drv < trt:
                status = "fail"; msg = f"Driver supports CUDA {cuda_max}, but torch wants CUDA {torch_cuda}."
            elif drv != trt:
                status = "warn"; msg = f"Driver max CUDA {cuda_max} != torch CUDA {torch_cuda}. Usually OK if driver>=runtime, verify with NVIDIA matrix."
            else:
                status = "ok"; msg = f"Driver max CUDA {cuda_max} matches torch CUDA {torch_cuda}."
    except Exception:
        status = "info"; msg = "Could not parse versions."
    return {"name":"driver_vs_torch_cuda","status":status,"message":msg,"evidence":{"driver_cuda_max":cuda_max,"torch_cuda":torch_cuda}}

def check_nvcc_vs_torch_cuda(facts: Dict[str,Any]) -> Dict[str,Any]:
    nvcc = facts.get("cuda",{}).get("nvcc_version","")
    torch_cuda = parse_torch_quick(facts.get("torch",{}).get("quick","")).get("torch.version.cuda","")
    if not nvcc:
        return {"name":"nvcc_vs_torch_cuda","status":"info","message":"nvcc not found (fine if building via PyTorch toolchain).","evidence":{}}
    try:
        nvcc_mm = ".".join(nvcc.split(".")[:2])
        t_mm = ".".join(torch_cuda.split(".")[:2]) if torch_cuda else ""
        if not t_mm:
            return {"name":"nvcc_vs_torch_cuda","status":"warn","message":f"nvcc {nvcc} present, but torch reports no CUDA runtime.","evidence":{"nvcc":nvcc}}
        if nvcc_mm != t_mm:
            return {"name":"nvcc_vs_torch_cuda","status":"warn","message":f"nvcc {nvcc} != torch CUDA {torch_cuda}. Prefer matching minor.","evidence":{"nvcc":nvcc,"torch_cuda":torch_cuda}}
        return {"name":"nvcc_vs_torch_cuda","status":"ok","message":f"nvcc {nvcc} matches torch CUDA {torch_cuda}.","evidence":{"nvcc":nvcc,"torch_cuda":torch_cuda}}
    except Exception:
        return {"name":"nvcc_vs_torch_cuda","status":"info","message":"Could not parse versions.","evidence":{"nvcc":nvcc,"torch_cuda":torch_cuda}}

def check_torch_nightly(facts: Dict[str,Any]) -> Dict[str,Any]:
    tv = parse_torch_quick(facts.get("torch",{}).get("quick","")).get("torch.__version__","")
    if "dev" in tv or "+git" in tv:
        return {"name":"torch_nightly","status":"warn","message":f"Using dev/nightly torch ({tv}). Prebuilt CUDA extensions often break; rebuild from source or pin stable.","evidence":{"torch_version":tv}}
    return {"name":"torch_nightly","status":"ok","message":f"torch appears stable ({tv}).","evidence":{"torch_version":tv}}

def check_multiple_cuda_toolkits(facts: Dict[str,Any]) -> Dict[str,Any]:
    listing = facts.get("cuda",{}).get("usr_local","")
    paths = [line.strip() for line in listing.splitlines() if "cuda" in line]
    if len(paths) > 1:
        return {"name":"multiple_cuda_toolkits","status":"info","message":"Multiple CUDA dirs under /usr/local detected. Ensure the intended one is active.","evidence":{"dirs":paths}}
    return {"name":"multiple_cuda_toolkits","status":"ok","message":"Single (or no) CUDA toolkit in /usr/local.","evidence":{"dirs":paths}}

def check_ld_library_path(facts: Dict[str,Any]) -> Dict[str,Any]:
    ld = facts.get("env",{}).get("LD_LIBRARY_PATH","")
    if ld:
        return {"name":"ld_library_path","status":"info","message":"LD_LIBRARY_PATH is set—helpful but can hide mismatches.","evidence":{"LD_LIBRARY_PATH":ld}}
    return {"name":"ld_library_path","status":"ok","message":"LD_LIBRARY_PATH is empty.","evidence":{"LD_LIBRARY_PATH":ld}}

def check_cudnn_visibility(facts: Dict[str,Any]) -> Dict[str,Any]:
    ld = facts.get("cuda",{}).get("ldconfig_cuda","")
    found = bool(re.search(r"libcudnn(?:_|\.so)", ld))
    if found:
        return {"name":"cudnn_visibility","status":"ok","message":"cuDNN libraries visible via ldconfig.","evidence":{}}
    return {"name":"cudnn_visibility","status":"info","message":"No cuDNN libs visible via ldconfig (PyTorch may bundle).","evidence":{}}

def find_flashattn_so(facts: Dict[str,Any]) -> Optional[str]:
    locate = facts.get("flashattn",{}).get("locate","")
    for line in locate.splitlines():
        if "->" in line:
            _, path = line.split("->",1)
            path = path.strip()
            if path.endswith(".so") and Path(path).exists():
                return path
    return None

def check_flashattn_binary(out_dir: Path, facts: Dict[str,Any]) -> Dict[str,Any]:
    so = find_flashattn_so(facts)
    if not so:
        res = {"name":"flashattn_binary","status":"info","message":"flash-attn not found in site-packages.","evidence":{"found":False}}
        write_json(out_dir / "flashattn_check.json", res)
        return res
    ldd_r = run(f"ldd -r {shlex.quote(so)}")
    undef = parse_ldd_undefined(ldd_r)
    status = "ok" if not undef else "fail"
    msg = f"Analyzed {so}. "
    if undef:
        if any("c10::" in u or "c10" in u for u in undef):
            msg += "Unresolved c10/libtorch symbols → likely Torch/ABI mismatch. Rebuild flash-attn from source without build isolation."
        else:
            msg += "Unresolved symbols detected."
    else:
        msg += "No unresolved symbols from ldd -r."
    res = {"name":"flashattn_binary","status":status,"message":msg,"evidence":{"so_path":so,"undefined":undef,"ldd_r":ldd_r}}
    write_json(out_dir / "flashattn_check.json", res)
    return res

def run_checks(out_dir: Path, facts: Dict[str,Any]) -> List[Dict[str,Any]]:
    checks = [
        check_driver_vs_torch_cuda(facts),
        check_nvcc_vs_torch_cuda(facts),
        check_torch_nightly(facts),
        check_multiple_cuda_toolkits(facts),
        check_ld_library_path(facts),
        check_cudnn_visibility(facts),
        check_flashattn_binary(out_dir, facts),
    ]
    return checks

# -----------------------------
# Online lookups (auto)
# -----------------------------

def http_get(url: str, max_time: int = 10) -> Dict[str,Any]:
    ok = False
    txt = ""
    if which("curl"):
        txt = run(f"curl -LfsS --max-time {max_time} {shlex.quote(url)}")
        ok = not txt.startswith("ERR(") and not txt.startswith("ERR:")
    else:
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=max_time) as r:
                txt = r.read().decode("utf-8","replace")
                ok = True
        except Exception as e:
            txt = f"ERR: {e}"
            ok = False
    return {"url": url, "ok": ok, "snippet": txt[:4000]}

def do_online(facts: Dict[str,Any]) -> Dict[str,Any]:
    # Decide CUDA tag from torch.version.cuda (e.g., 12.8 -> cu128)
    tq = parse_torch_quick(facts.get("torch",{}).get("quick",""))
    t_cuda = tq.get("torch.version.cuda","") or ""
    cuda_tag = None
    if re.match(r"^\d+\.\d+$", t_cuda):
        parts = t_cuda.split(".")
        cuda_tag = f"cu{parts[0]}{parts[1]}"
    online = {"status": "skipped", "reason": "no network"}
    # Ping a stable host
    if can_reach("https://download.pytorch.org/"):
        online["status"] = "ok"
        online["reason"] = ""
        # Fetch PyTorch wheel index for cuda tag (if known)
        if cuda_tag:
            online["pytorch_index"] = http_get(f"https://download.pytorch.org/whl/{cuda_tag}/")
        # NVIDIA CUDA release notes (for driver/runtime notes)
        online["cuda_release_notes"] = http_get("https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html")
        # FlashAttention README
        online["flashattn_readme"] = http_get("https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/README.md")
    else:
        online["status"] = "skipped"
        online["reason"] = "no network connectivity or no curl/urllib"
    return online

# -----------------------------
# Optional LLM summarization (auto)
# -----------------------------

def try_llm(online: Dict[str,Any]) -> Dict[str,Any]:
    """Summarize online docs into machine-usable JSON if OpenAI client is available."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return {"status":"skipped","reason":"OPENAI_API_KEY not set"}
    try:
        from openai import OpenAI
    except Exception as e:
        return {"status":"skipped","reason":"openai package not installed"}
    try:
        client = OpenAI()
        prompt = {
            "role": "user",
            "content": json.dumps({
                "task": "Extract minimal, actionable compat hints.",
                "want_schema": {
                    "pytorch_index_present": "bool",
                    "cuda_release_notes_has_12x": "bool",
                    "flashattn_requires": "string (one line)",
                },
                "snippets": {
                    "pytorch_index": online.get("pytorch_index",{}).get("snippet",""),
                    "cuda_release_notes": online.get("cuda_release_notes",{}).get("snippet",""),
                    "flashattn_readme": online.get("flashattn_readme",{}).get("snippet",""),
                }
            }, ensure_ascii=False)
        }
        # New Responses API (if available)
        resp = client.responses.create(model=os.environ.get("OPENAI_MODEL","gpt-5"),
                                       input=[{"role":"system","content":"Return STRICT JSON only."}, prompt])
        txt = getattr(resp, "output_text", "") or ""
        # Fallback to JSON heuristic
        try:
            data = json.loads(txt)
        except Exception:
            start, end = txt.find("{"), txt.rfind("}")
            data = json.loads(txt[start:end+1]) if start!=-1 and end!=-1 else {"raw": txt}
        return {"status":"ok","data":data}
    except Exception as e:
        return {"status":"skipped","reason":str(e)}

# -----------------------------
# Actions
# -----------------------------

def recommend(facts: Dict[str,Any], checks: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    actions: List[Dict[str,Any]] = []
    has_flash_fail = any(c["name"]=="flashattn_binary" and c["status"]=="fail" for c in checks)
    torch_is_nightly = any(c["name"]=="torch_nightly" and c["status"]=="warn" for c in checks)
    tq = parse_torch_quick(facts.get("torch",{}).get("quick",""))
    t_cuda = tq.get("torch.version.cuda","") or ""
    cuda_tag = f"cu{''.join(t_cuda.split('.')[:2])}" if re.match(r'^\d+\.\d+$', t_cuda) else "cuXX"

    if has_flash_fail:
        actions.append({
            "title": "Rebuild flash-attn against current torch (no build isolation)",
            "commands": [
                "python - <<'PY'\nimport importlib.util\ns=importlib.util.find_spec('flash_attn')\nprint(s.origin if s else 'flash-attn not installed')\nPY",
                "pip uninstall -y flash-attn",
                "pip cache purge",
                "rm -rf \"${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions}\"/*",
                "MAX_JOBS=${MAX_JOBS:-4} pip install -v --no-build-isolation --no-cache-dir flash-attn",
            ],
            "why": "Prebuilt wheels often target a different libtorch ABI; source build binds to your exact torch."
        })

    if torch_is_nightly:
        actions.append({
            "title": "Consider pinning a stable torch for your CUDA line",
            "commands": [
                f"# Example (edit version as desired), pinned to PyTorch's {cuda_tag} index:",
                f"pip install --force-reinstall --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/{cuda_tag}",
            ],
            "why": "Nightlies change ABI; stable releases reduce extension breakage."
        })

    if any(c["name"]=="nvcc_vs_torch_cuda" and c["status"]=="warn" for c in checks):
        actions.append({
            "title": "Align nvcc with torch.version.cuda (optional)",
            "commands": [
                "ls -l /usr/local | grep cuda",
                "which nvcc && nvcc --version",
            ],
            "why": "Mismatched nvcc may compile against headers/libs that differ from runtime."
        })

    if any(c["name"]=="driver_vs_torch_cuda" and c["status"] in ("warn","fail") for c in checks):
        actions.append({
            "title": "Verify driver ↔ CUDA runtime compatibility",
            "commands": [
                "nvidia-smi",
                "# If driver CUDA max < torch CUDA, update driver or install a torch build for a lower CUDA line.",
            ],
            "why": "Driver must support the CUDA runtime your torch was built against."
        })

    # Always include cache hygiene when switching CUDA/torch
    actions.append({
        "title": "Clear caches when switching torch/CUDA lines",
        "commands": [
            "pip cache purge",
            "rm -rf \"${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions}\"/*",
        ],
        "why": "Stale compiled artifacts can keep failing after upgrades."
    })
    return actions

def write_fix_plan(out_dir: Path, actions: List[Dict[str,Any]]) -> None:
    lines = ["#!/usr/bin/env bash","set -euo pipefail","echo 'Review these commands before running.'","echo"]
    for i,a in enumerate(actions,1):
        lines.append(f"echo '--- Step {i}: {a.get('title','')}'")
        for c in a.get("commands",[]):
            lines.append(c)
        lines.append("echo")
    path = out_dir / "fix_plan.sh"
    write_text(path, "\n".join(lines) + "\n")
    os.chmod(path, 0o755)

# -----------------------------
# Main (one command)
# -----------------------------

def main():
    out_dir = Path(f"./ml_doctor_{now()}").resolve()
    ensure_dir(out_dir)
    console_lines = []

    def clog(s: str):
        print(s, flush=True)
        console_lines.append(s)

    clog("== ml-doctor: probing environment ==")
    facts = probe(out_dir)
    clog(".. probe complete")

    clog("== ml-doctor: running checks ==")
    checks = run_checks(out_dir, facts)
    for c in checks:
        clog(f"[{c['status'].upper():4}] {c['name']}: {c['message']}")

    clog("== ml-doctor: online lookups (auto) ==")
    online = do_online(facts)
    if online.get("status") == "ok":
        clog(".. online lookups succeeded")
    else:
        clog(f".. skipped online ({online.get('reason','unknown')})")

    clog("== ml-doctor: optional LLM summarization (auto) ==")
    llm = try_llm(online)
    if llm.get("status") == "ok":
        clog(".. LLM summarization succeeded")
    else:
        clog(f".. skipped LLM ({llm.get('reason','unknown')})")

    clog("== ml-doctor: planning actions ==")
    actions = recommend(facts, checks)
    write_fix_plan(out_dir, actions)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "facts_path": str(out_dir / "facts.json"),
        "checks": checks,
        "online": online,
        "llm": llm,
        "actions": actions,
    }
    write_json(out_dir / "report.json", report)
    write_text(out_dir / "console_summary.txt", "\n".join(console_lines))

    clog("")
    clog("Artifacts:")
    clog(f" - {out_dir/'facts.json'}")
    clog(f" - {out_dir/'report.json'}")
    clog(f" - {out_dir/'fix_plan.sh'}")
    if (out_dir / 'flashattn_check.json').exists():
        clog(f" - {out_dir/'flashattn_check.json'}")
    clog("")
    clog("Done.")

if __name__ == "__main__":
    main()
