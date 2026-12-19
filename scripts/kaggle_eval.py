"""[TIER-BOILERPLATE] Stage a clean eval bundle and run Kaggle 2x T4 evals via Kaggle CLI."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE_DIR = REPO_ROOT / ".cache" / "kaggle_stage"
BUNDLE_FILES = (
    "backend/models/contracts.py", "backend/evals/eval_sql.py", "backend/evals/eval_python.py",
    "backend/evals/run_eval.py", "data/processed/sql/sql_gretelai_test.jsonl",
    "data/processed/python/py_mbppplus_test.jsonl",
)
VALID_PAIRS = ("base", "lora", "coder7b")

DRIVER_TEMPLATE = '''import json, os, shutil, subprocess, sys, tarfile
from pathlib import Path
import torch

PAIRS, LIMIT, SLUG, USER = __PAIRS__, __LIMIT__, __SLUG__, __USER__
REPO, OUT = Path("/kaggle/working/repo"), Path("/kaggle/working/evals")
Q3, Q7 = "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen2.5-Coder-7B-Instruct"
SPECS = {
    "base": (Q3, None, None, False),
    "lora": (Q3, "Nhat42/devdesk-sql-copilot-lora", "Nhat42/devdesk-python-code-lora", False),
    "coder7b": (Q7, None, None, True),
}

def setup_repo() -> None:
    cands = [Path(f"/kaggle/input/{SLUG}"), Path(f"/kaggle/input/datasets/{USER}/{SLUG}")]
    src = next((p for p in cands if p.exists()), None)
    if src is None:
        raise FileNotFoundError(f"Dataset not found in {cands}")
    shutil.rmtree(REPO, ignore_errors=True)
    REPO.mkdir(parents=True, exist_ok=True)
    if (arc := src / "devdesk_bundle.tar.gz").exists():
        with tarfile.open(arc, "r:gz") as tf:
            tf.extractall(REPO)
    else:
        for d in ("backend", "data"):
            if (src / d).exists():
                shutil.copytree(src / d, REPO / d, dirs_exist_ok=True)

def build_cmd(skill: str, model: str, adapter: str | None, b4: bool, name: str) -> list:
    cmd = [sys.executable, "-m", "backend.evals.run_eval", "--skill", skill, "--model-id", model,
           "--batch-size", "8", "--output-dir", str(OUT), "--run-name", name]
    cmd += (["--adapter-id", adapter] if adapter else []) + (["--load-in-4bit"] if b4 else [])
    return cmd + (["--limit", str(LIMIT)] if LIMIT is not None else [])

def main() -> None:
    gpus = torch.cuda.device_count()
    print(f"GPUs ({gpus}): {[torch.cuda.get_device_name(i) for i in range(gpus)]}", flush=True)
    pkgs = ["peft>=0.22.0", "transformers>=4.51.0", "bitsandbytes", "accelerate", "pydantic"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
    setup_repo()
    OUT.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(REPO), "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    for pair in PAIRS:
        model, sql_ad, py_ad, b4 = SPECS[pair]
        cmds = [build_cmd(sk, model, ad, b4, f"{sk}_{pair}")
                for sk, ad in (("sql", sql_ad), ("python", py_ad))]
        if gpus >= 2:
            ps = [subprocess.Popen(c, cwd=REPO, env={**env, "CUDA_VISIBLE_DEVICES": str(i)})
                  for i, c in enumerate(cmds)]
            if any(codes := [p.wait() for p in ps]):
                raise RuntimeError(f"Pair {pair} failed: {codes}")
        else:
            for c in cmds:
                subprocess.run(c, cwd=REPO, env={**env, "CUDA_VISIBLE_DEVICES": "0"}, check=True)
    summary = [json.loads(p.read_text()) for p in sorted(OUT.glob("*/metrics.json"))]
    (OUT / "summary_table.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    shutil.rmtree(REPO, ignore_errors=True)

if __name__ == "__main__":
    main()
'''


def _username(cli_user: str | None) -> str:
    if cli_user or (cli_user := os.getenv("KAGGLE_USERNAME")):
        return cli_user
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if cfg.exists() and (user := json.loads(cfg.read_text(encoding="utf-8")).get("username")):
        return str(user)
    raise SystemExit("Missing Kaggle username: pass --username or set KAGGLE_USERNAME in .env.")


def _kaggle(args: list[str], capture: bool = False) -> subprocess.CompletedProcess[str]:
    exe = shutil.which("kaggle") or str(Path.home() / ".local" / "bin" / "kaggle")
    return subprocess.run([exe, *args], env=os.environ.copy(), text=True, capture_output=capture)


def _stage(user: str, args: argparse.Namespace, pairs: list[str]) -> tuple[Path, Path, Path]:
    ds_dir, kn_dir = STAGE_DIR / "dataset", STAGE_DIR / "kernel"
    shutil.rmtree(STAGE_DIR, ignore_errors=True)
    ds_dir.mkdir(parents=True, exist_ok=True)
    kn_dir.mkdir(parents=True, exist_ok=True)
    archive = ds_dir / "devdesk_bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for rel in BUNDLE_FILES:
            if not (src := REPO_ROOT / rel).exists():
                raise SystemExit(f"Missing bundle file: {src}")
            tf.add(src, arcname=rel)
    ds_meta = {"title": "DevDesk-AI Phase 1 Eval Bundle", "id": f"{user}/{args.dataset_slug}",
               "licenses": [{"name": "CC0-1.0"}]}
    kn_meta = {"id": f"{user}/{args.kernel_slug}", "title": "DevDesk-AI Phase 1 Eval",
               "code_file": "kaggle_driver.py", "language": "python", "kernel_type": "script",
               "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
               "enable_internet": "true", "dataset_sources": [f"{user}/{args.dataset_slug}"],
               "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")
    (kn_dir / "kernel-metadata.json").write_text(json.dumps(kn_meta, indent=2), encoding="utf-8")
    drv = DRIVER_TEMPLATE
    for k, v in (("__PAIRS__", pairs), ("__LIMIT__", args.limit),
                 ("__SLUG__", args.dataset_slug), ("__USER__", user)):
        drv = drv.replace(k, repr(v))
    (kn_dir / "kaggle_driver.py").write_text(drv, encoding="utf-8")
    return ds_dir, kn_dir, archive


def _notify_desktop(title: str, body: str) -> None:
    print("\a", end="", flush=True)
    ps = shutil.which("powershell.exe") or (
        "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    if not Path(ps).exists():
        return
    t, b = title.replace("'", "''"), body.replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Windows.Forms;"
        "$n = New-Object System.Windows.Forms.NotifyIcon;"
        "$n.Icon = [System.Drawing.SystemIcons]::Information;"
        f"$n.Visible = $true; $n.ShowBalloonTip(6000, '{t}', '{b}', 'Info');"
        "Start-Sleep -Seconds 2; $n.Dispose()"
    )
    try:
        subprocess.run([ps, "-NoProfile", "-Command", script], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
    except (OSError, subprocess.SubprocessError):
        pass


def _pull_outputs(slug: str) -> int:
    tmp = REPO_ROOT / ".cache" / "kaggle_pull_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    if (res := _kaggle(["kernels", "output", slug, "-p", str(tmp), "-o"])).returncode != 0:
        return res.returncode
    latest = REPO_ROOT / "outputs" / "evals" / "latest"
    shutil.rmtree(latest, ignore_errors=True)
    latest.mkdir(parents=True, exist_ok=True)
    src_evals = tmp / "evals" if (tmp / "evals").is_dir() else tmp
    shutil.copytree(src_evals, latest, dirs_exist_ok=True)
    if src_evals != tmp:
        for log in tmp.glob("*.log"):
            shutil.copy2(log, latest / log.name)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    hist = REPO_ROOT / "outputs" / "evals" / "history" / stamp
    shutil.copytree(latest, hist, dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Saved latest -> {latest} | archive -> {hist}")
    summary = latest / "summary_table.json"
    if summary.exists():
        print(summary.read_text(encoding="utf-8"))
    return 0


def _kernel_status_line(slug: str) -> tuple[int, str]:
    res = _kaggle(["kernels", "status", slug], capture=True)
    lines = (res.stdout or res.stderr).strip().splitlines()
    return res.returncode, (lines[-1] if lines else "unknown")


def _sleep_with_spinner(wait_sec: int, t0: float, line: str, is_tty: bool) -> None:
    """Sleep `wait_sec` seconds while ticking a 1-line tqdm-style spinner on TTY."""
    if not is_tty:
        time.sleep(wait_sec)
        return
    frames = "|/-\\"
    for step in range(wait_sec):
        mm, ss = divmod(int(time.monotonic() - t0), 60)
        print(f"\r{frames[step % 4]} [{mm:02d}:{ss:02d}] {line}\x1b[K", end="", flush=True)
        time.sleep(1)


def _wait_and_pull(
    slug: str, poll_sec: int, initial_delay: int = 0, queue_warn_sec: int = 120
) -> int:
    if initial_delay > 0:
        print(f"Waiting {initial_delay}s for Kaggle to queue {slug}...", flush=True)
        time.sleep(initial_delay)
    t0, queued_since, running_since, warned, prev = time.monotonic(), None, None, False, None
    is_tty = sys.stdout.isatty()
    while True:
        _, line = _kernel_status_line(slug)
        upper = line.upper()
        mm, ss = divmod(int(time.monotonic() - t0), 60)
        if is_tty:
            print(f"\r| [{mm:02d}:{ss:02d}] {line}\x1b[K", end="", flush=True)
        elif line != prev:
            print(f"[{mm:02d}:{ss:02d}] {line}", flush=True)
            prev = line
        if "COMPLETE" in upper:
            if is_tty:
                print()
            code = _pull_outputs(slug)
            _notify_desktop("DevDesk-AI Kaggle Eval", f"COMPLETE: {slug}")
            return code
        if "ERROR" in upper or "CANCEL" in upper:
            if is_tty:
                print()
            _notify_desktop("DevDesk-AI Kaggle Eval", f"FAILED: {slug}")
            return 1
        if "QUEUED" in upper:
            queued_since = queued_since or time.monotonic()
            if not warned and time.monotonic() - queued_since >= queue_warn_sec:
                if is_tty:
                    print()
                print(
                    f"[WARN] QUEUED > {queue_warn_sec}s. Check Active Events: "
                    f"https://www.kaggle.com/code/{slug}",
                    flush=True,
                )
                _notify_desktop("DevDesk-AI Kaggle Warning", f"QUEUED > {queue_warn_sec}s: {slug}")
                warned = True
        else:
            queued_since = None
        running_since = (running_since or time.monotonic()) if "RUNNING" in upper else None
        # Poll often during queue/startup, then relax to >=60s once RUNNING stabilizes.
        wait_sec = (
            max(poll_sec * 3, 60)
            if running_since and time.monotonic() - running_since >= 60
            else max(1, poll_sec)
        )
        _sleep_with_spinner(wait_sec, t0, line, is_tty)


def cmd_push(args: argparse.Namespace) -> None:
    pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    if not pairs or any(p not in VALID_PAIRS for p in pairs):
        raise SystemExit(f"Invalid --pairs {pairs!r}; expected subset of {VALID_PAIRS}.")
    user = _username(args.username)
    ds_dir, kn_dir, archive = _stage(user, args, pairs)
    print(f"Staged {len(BUNDLE_FILES)} files -> {archive} ({archive.stat().st_size / 1024:.1f} KB)")
    for rel in BUNDLE_FILES:
        print(f"  - {rel}")
    if args.dry_run:
        print(f"[dry-run] kaggle datasets create|version -p {ds_dir} ({user}/{args.dataset_slug})")
        print(f"[dry-run] kaggle kernels push -p {kn_dir} --accelerator {args.accelerator}")
        if args.wait:
            print(f"[dry-run] wait & auto-pull ({args.poll_sec}s, warn>{args.queue_warn_sec}s)")
        return
    kn_slug = f"{user}/{args.kernel_slug}"
    if not args.force:
        rc, line = _kernel_status_line(kn_slug)
        if rc == 0 and ("RUNNING" in line.upper() or "QUEUED" in line.upper()):
            raise SystemExit(
                f"Kernel {kn_slug} is already active ({line}). Use 'watch' or --force."
            )
    slug = f"{user}/{args.dataset_slug}"
    exists = _kaggle(["datasets", "status", slug], capture=True).returncode == 0
    ds_args = (["datasets", "version", "-p", str(ds_dir), "-m", "Update eval bundle"]
               if exists else ["datasets", "create", "-p", str(ds_dir)])
    if (res := _kaggle(ds_args)).returncode != 0:
        raise SystemExit(res.returncode)
    for _ in range(18):
        if "ready" in _kaggle(["datasets", "status", slug], capture=True).stdout.lower():
            break
        time.sleep(5)
    push = _kaggle(["kernels", "push", "-p", str(kn_dir), "--accelerator", args.accelerator])
    if push.returncode != 0 or not args.wait:
        raise SystemExit(push.returncode)
    raise SystemExit(
        _wait_and_pull(kn_slug, args.poll_sec, initial_delay=15, queue_warn_sec=args.queue_warn_sec)
    )


def cmd_op(args: argparse.Namespace) -> None:
    slug = f"{_username(args.username)}/{args.kernel_slug}"
    if args.cmd == "pull":
        raise SystemExit(_pull_outputs(slug))
    if args.cmd == "watch":
        raise SystemExit(_wait_and_pull(slug, args.poll_sec, 0, args.queue_warn_sec))
    if args.cmd == "ps":
        for hdr, cmd in (
            ("=== Kernel Status ===", ["kernels", "status", slug]),
            (
                "=== Recent Kernels ===",
                ["kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", "5"],
            ),
            ("=== Weekly Quota ===", ["quota"]),
        ):
            print(hdr, flush=True)
            _kaggle(cmd)
        return
    raise SystemExit(_kaggle(["kernels", args.cmd, slug]).returncode)


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    p = argparse.ArgumentParser(description="Automate Kaggle 2x T4 eval via Kaggle CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("push", "status", "logs", "pull", "watch", "ps"):
        op = sub.add_parser(name, help=f"Run kaggle {name}.")
        op.add_argument("--kernel-slug", default="devdesk-ai-phase-1-eval")
        op.add_argument("--username", default=None)
        if name in ("push", "watch"):
            op.add_argument("--poll-sec", type=int, default=30)
            op.add_argument("--queue-warn-sec", type=int, default=120)
        if name == "push":
            op.add_argument("--limit", type=int, default=None)
            op.add_argument("--pairs", default=",".join(VALID_PAIRS))
            op.add_argument("--dataset-slug", default="devdesk-eval-bundle")
            op.add_argument("--accelerator", default="NvidiaTeslaT4")
            op.add_argument("--dry-run", action="store_true")
            op.add_argument("--wait", action="store_true")
            op.add_argument("--force", action="store_true")
    args = p.parse_args()
    cmd_push(args) if args.cmd == "push" else cmd_op(args)


if __name__ == "__main__":
    main()
