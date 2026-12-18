"""Rebuild local runtime assets; never installs packages into the shared system."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from .config import PROJECT, TAU_COMMIT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python312", required=True)
    parser.add_argument("--project", default=str(PROJECT))
    parser.add_argument("--scaffold", required=True)
    args = parser.parse_args()
    project, scaffold = Path(args.project).resolve(), Path(args.scaffold).resolve()
    scaffold.mkdir(parents=True, exist_ok=True)
    (scaffold / "tmp").mkdir(exist_ok=True)
    env = dict(os.environ, PIP_CACHE_DIR=str(scaffold / "pip-cache"),
               npm_config_cache=str(scaffold / "npm-cache"), TMPDIR=str(scaffold / "tmp"))
    def run(command, cwd=project):
        subprocess.run(command, cwd=cwd, env=env, check=True)
    version = subprocess.check_output([args.python312, "-c", "import sys;print('%d.%d'%sys.version_info[:2])"], text=True).strip()
    if version not in {"3.12", "3.13"}:
        raise ValueError("official_tau2_requires_python_3_12_or_3_13")
    source = project / "vendor/tau2-bench"
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--no-checkout", "https://github.com/sierra-research/tau2-bench.git", str(source)])
        run(["git", "checkout", "--detach", TAU_COMMIT], cwd=source)
    elif subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip() != TAU_COMMIT:
        raise ValueError("existing_tau_checkout_has_wrong_commit")
    venv = project / ".venv-banking"
    if not venv.exists():
        run([args.python312, "-m", "venv", str(venv)])
    run([str(venv / "bin/pip"), "install", "-r", str(project / "requirements-banking.lock")])
    node = project / "runtime/node"
    node.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(project / "configs/node-package.json", node / "package.json")
    shutil.copyfile(project / "configs/node-package-lock.json", node / "package-lock.json")
    run(["npm", "ci", "--prefix", str(node)])
    lock = json.loads((project / "configs/system-dependencies.lock.json").read_text())
    debs = scaffold / "debs"
    debs.mkdir(exist_ok=True)
    for name, spec in lock["packages"].items():
        run(["apt-get", "download", f"{name}={spec['version']}"], cwd=debs)
        path = debs / spec["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError("system_package_hash_mismatch:" + name)
        run(["dpkg-deb", "-x", str(path), str(project / "runtime/system")])
    print("Runtime installed. Run doctor and task acceptance; nested srt may be unavailable on this kernel.")


if __name__ == "__main__":
    main()
