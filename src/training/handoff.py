"""G3: package adapter B and its training args for Member 4, check and load the package, push the small files to a GitHub branch.

adapters/ and *.safetensors are git-ignored (roadmap: adapters are not committed), so the adapter travels as release/adapter_B.zip
with a manifest of sha256 hashes; ensure_adapter() unpacks it back into adapters/adapter_B, the folder the harness expects.
"""
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

GITHUB_USER, REPO_NAME = "BoiAkay", "LLm-Assignment-1-Group-232"
CLEAN_URL = f"https://github.com/{GITHUB_USER}/{REPO_NAME}.git"
ZIP_NAME, MANIFEST_NAME = "adapter_B.zip", "adapter_B_manifest.json"
RECORDS = ("training_args.json", "b2_hyperparameter_table.csv", "b2_heldout_loss.csv", "loss_curve.png", "b2_sweep_curves.png", "adapter_outputs.csv",
           "b3_adapted_outputs.json", "b3_baseline_outputs.json", "b3_side_by_side.csv", "b3_final_table.csv", "b3_discussion.txt", "b3_analysis.md",
           "b3_ratings_auto_rule.csv", "b3_ratings_auto_judge.csv", "b3_raters.json", "b3_blind_key.json",
           "b2_quick_read.json", "b3_generated_rows.json")
SECRET_RE = re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
TEXT_SUFFIXES = {".json", ".csv", ".md", ".txt"}
MAX_MB = 25


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_adapter(repo, out_dir=None):
    """adapters/adapter_B + results/training_args.json -> release/adapter_B.zip and release/adapter_B_manifest.json (returned)."""
    repo = Path(repo)
    src, args = repo / "adapters" / "adapter_B", repo / "results" / "training_args.json"
    files = {"adapter_config.json": src / "adapter_config.json", "adapter_model.safetensors": src / "adapter_model.safetensors", "training_args.json": args}
    missing = [n for n, p in files.items() if not p.exists()]
    assert not missing, f"{missing} not found: run B2.2 (select_and_publish) first"
    out = Path(out_dir or repo / "release")
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / ZIP_NAME
    with zipfile.ZipFile(zip_path, "w") as z:
        for name, p in files.items():
            info = zipfile.ZipInfo(f"adapter_B/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
    rec = json.loads(args.read_text(encoding="utf-8"))
    manifest = {"adapter": "B", "selected_run": rec["selected_run"], "base_model": rec["base_model"], "quantization": rec["quantization"],
                "adapter_config": rec["adapter_config"], "heldout": rec["heldout"], "dataset": rec["dataset"],
                "files": {n: {"bytes": p.stat().st_size, "sha256": _sha(p)} for n, p in files.items()},
                "zip": {"name": ZIP_NAME, "bytes": zip_path.stat().st_size, "sha256": _sha(zip_path)},
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "how_to_load": ["from src.training.handoff import load_adapter_b",
                                "tok, model = load_adapter_b(REPO_DIR)   # unpacks release/adapter_B.zip into adapters/adapter_B, checks sha256, loads NF4 base + adapter",
                                "or plain PEFT: PeftModel.from_pretrained(base_model, 'adapters/adapter_B') with the tokenizer of base_model"]}
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_package(repo, out_dir=None):
    """Check the zip against the manifest (hashes of the zip and of every file inside, adapter rank and target modules); returns the manifest."""
    out = Path(out_dir or Path(repo) / "release")
    man = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    zip_path = out / man["zip"]["name"]
    assert _sha(zip_path) == man["zip"]["sha256"], f"{zip_path.name} does not match its manifest (changed or incomplete copy)"
    with zipfile.ZipFile(zip_path) as z:
        for name, meta in man["files"].items():
            assert hashlib.sha256(z.read(f"adapter_B/{name}")).hexdigest() == meta["sha256"], f"{name} inside the zip is damaged"
        cfg = json.loads(z.read("adapter_B/adapter_config.json"))
    want = man["adapter_config"]
    assert cfg["r"] == want["r"] and sorted(cfg["target_modules"]) == sorted(want["target_modules"]), "adapter_config.json differs from the manifest"
    return man


def ensure_adapter(repo, out_dir=None):
    """Make adapters/adapter_B exist and match the manifest (unpacks the verified zip when needed); returns the folder."""
    repo = Path(repo)
    man = verify_package(repo, out_dir)
    dest = repo / "adapters" / "adapter_B"
    if all((dest / n).exists() and _sha(dest / n) == m["sha256"] for n, m in man["files"].items()):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(Path(out_dir or repo / "release") / man["zip"]["name"]) as z:
        for name in man["files"]:
            (dest / name).write_bytes(z.read(f"adapter_B/{name}"))
    return dest


def load_adapter_b(repo, model_id=None, out_dir=None):
    """(tokenizer, model): the NF4 base model of the manifest with adapter B on top, ready for generation."""
    from src.training.load_model import load_model, load_tokenizer
    path = ensure_adapter(repo, out_dir)
    base = model_id or json.loads((Path(out_dir or Path(repo) / "release") / MANIFEST_NAME).read_text(encoding="utf-8"))["base_model"]
    return load_tokenizer(base), load_model(base, "adapter", path)


def _token():
    try:
        from google.colab import userdata
        token = (userdata.get("GITHUB_TOKEN") or "").strip()
    except Exception:
        token = ""
    token = token or os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        from getpass import getpass
        token = getpass("GITHUB_TOKEN not found. Paste your GitHub PAT (hidden) and press Enter: ").strip()
    assert token, "empty token: add GITHUB_TOKEN as a Colab secret or environment variable"
    return token


def _git(cwd, *args, auth=None, check=True):
    cmd = ["git"] + (["-c", "credential.helper=", "-c", f"http.https://github.com/.extraheader=AUTHORIZATION: basic {auth}"] if auth else []) + ["-C", str(cwd), *args]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": ""})
    out = (r.stdout + r.stderr).replace(auth or "\0", "***")
    if check and r.returncode:
        raise RuntimeError(f"git {args[0]} failed (exit {r.returncode}): {out.strip()}")
    r.stdout, r.stderr = r.stdout.replace(auth or "\0", "***"), r.stderr.replace(auth or "\0", "***")
    return r


def sync(repo, branch="feat/m2-final-adapter", base="main", run=False, files=None, message=None, clone_url=None, token=None,
         git_name="Ayush Kumar Gupta", git_email="82391654+BoiAkay@users.noreply.github.com"):
    """Push the release files and the B2/B3 records to a branch (never forced, never main). run=False only lists what would be pushed."""
    repo = Path(repo)
    rels = [r for r in (files or [f"release/{ZIP_NAME}", f"release/{MANIFEST_NAME}", *[f"results/{n}" for n in RECORDS]]) if (repo / r).exists()]
    assert rels, "nothing to push: run B2.2, B3.2 and the G3 packaging first"
    for r in rels:
        p = repo / r
        assert p.stat().st_size <= MAX_MB * 1024 * 1024, f"{r} is larger than {MAX_MB} MB"
        assert p.suffix not in TEXT_SUFFIXES or not SECRET_RE.search(p.read_text(encoding="utf-8", errors="ignore")), f"token-like text found in {r}"
    print(f"{'Push' if run else 'Dry run, would push'} to branch {branch} (from {base}):")
    for r in rels:
        print(f"  {r:48s} {(repo / r).stat().st_size:>10,} bytes")
    if not run:
        print("RUN_SYNC = False: nothing was pushed. Set it to True and run the cell again to push.")
        return {"pushed": False, "files": rels}
    auth = None
    if clone_url is None:
        import requests
        token = token or _token()
        api = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
        assert requests.get("https://api.github.com/user", headers=api, timeout=20).status_code == 200, "token rejected by GitHub: create a new one"
        rp = requests.get(f"https://api.github.com/repos/{GITHUB_USER}/{REPO_NAME}", headers=api, timeout=20)
        assert rp.status_code == 200 and rp.json().get("permissions", {}).get("push"), "token cannot push: enable 'Contents: Read and write'"
        auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    tmp = tempfile.mkdtemp(prefix="m2_push_")
    try:
        _git(tmp, "clone", "--quiet", clone_url or CLEAN_URL, "clone", auth=auth)
        work = Path(tmp) / "clone"
        _git(work, "config", "user.name", git_name)
        _git(work, "config", "user.email", git_email)
        has = lambda ref: _git(work, "rev-parse", "--verify", "--quiet", ref, check=False).returncode == 0
        if has(f"refs/remotes/origin/{branch}"):
            _git(work, "checkout", "--quiet", "-B", branch, f"origin/{branch}")
        else:
            assert has(f"refs/remotes/origin/{base}"), f"origin/{base} not found"
            _git(work, "checkout", "--quiet", "-b", branch, "--no-track", f"origin/{base}")
        for r in rels:
            (work / r).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / r, work / r)
        _git(work, "add", "--", *rels)
        changed = _git(work, "diff", "--cached", "--name-status").stdout.strip()
        if changed:
            _git(work, "commit", "--quiet", "-m", message or "feat(m2): final adapter B, training args and B2/B3 records")
            print("Committed:\n  " + changed.replace("\n", "\n  "))
        else:
            print("The branch already has identical files: nothing to commit.")
        push = _git(work, "push", "-u", "origin", branch, auth=auth, check=False)
        assert push.returncode == 0, f"push failed (it is never forced): {push.stderr.strip()}"
        head = _git(work, "rev-parse", "HEAD").stdout.strip()
        assert _git(work, "ls-remote", "origin", f"refs/heads/{branch}", auth=auth).stdout.split()[:1] == [head], "GitHub does not show the pushed commit"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    url = f"https://github.com/{GITHUB_USER}/{REPO_NAME}/compare/{base}...{branch}?expand=1"
    print(f"[PASS] {branch} is at {head[:7]}. Open the pull request: {url}")
    return {"pushed": True, "files": rels, "head": head, "branch": branch, "pull_request": url}
