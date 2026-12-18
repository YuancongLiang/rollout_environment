"""Verify the pinned source/data snapshot before mounting it into a worker."""
import hashlib
import json
from pathlib import Path

from .config import TAU_COMMIT, BFCL_COMMIT
from .errors import EnvironmentError


def verify_assets(config, adapter):
    if adapter in {"bfcl_v4", "bfcl_v4_agentic"}:
        manifest = json.loads((Path(config.verifier_source) / "_vendor/bfcl_v4/MANIFEST.json").read_text())
        if manifest["commit"] != BFCL_COMMIT:
            raise EnvironmentError("source_version_mismatch", "BFCL")
        dependencies = verify_agentic_dependencies(config) if adapter == "bfcl_v4_agentic" else None
        return {"agentic_dependencies": dependencies, "bfcl_commit": BFCL_COMMIT, "embedding": embedding_lock(config) if adapter == "bfcl_v4_agentic" and config.embedding_source else None}
    if adapter == "tau_bench":
        from .tau_contract import COMMIT
        lock = json.loads(Path(__file__).with_name("tau-v2-assets.lock.json").read_text())
        if lock["commit"] != COMMIT:
            raise EnvironmentError("source_version_mismatch", "tau_bench")
        for relative, expected in lock["files"].items():
            path = Path(config.tau_v2_source) / relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise EnvironmentError("source_integrity_error", relative)
        if config.tau_custom_registry:
            from .tau_custom import read_registry
            read_registry(config.tau_custom_registry, config.tau_custom_registry_sha256)
        return {"tau_commit": COMMIT, "source_version": "2.0.0",
                "custom_registry_sha256": config.tau_custom_registry_sha256,
                "dependencies": verify_dependency_lock(config, "tau-v2-dependencies.lock.json")}
    if adapter != "tau3_banking":
        return {}
    lock = json.loads(Path(__file__).with_name("assets.lock.json").read_text())
    if lock["tau_commit"] != TAU_COMMIT:
        raise EnvironmentError("source_version_mismatch", "Banking")
    for relative, expected in lock["tau_files"].items():
        path = Path(config.tau_source) / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise EnvironmentError("source_integrity_error", relative)
    package = Path(config.node_root) / "node_modules/@anthropic-ai/sandbox-runtime/package.json"
    srt = json.loads(package.read_text())["version"] if package.exists() else "unavailable"
    if srt not in {"0.0.23", "unavailable"}:
        raise EnvironmentError("unsupported_srt_version", srt)
    return {"tau_commit": TAU_COMMIT, "asset_manifest_sha256": hashlib.sha256(Path(__file__).with_name("assets.lock.json").read_bytes()).hexdigest(), "srt_version": srt}


def embedding_lock(config):
    if not config.embedding_source:
        raise EnvironmentError("offline_embedding_asset_required")
    root = Path(config.embedding_source)
    lock = json.loads((root / "asset-lock.json").read_text())
    if (lock["model"] != "sentence-transformers/all-MiniLM-L6-v2" or
            lock["revision"] != "1110a243fdf4706b3f48f1d95db1a4f5529b4d41" or lock["device"] != "cpu"):
        raise EnvironmentError("embedding_version_mismatch")
    pinned = json.loads(Path(__file__).with_name("agentic-assets.lock.json").read_text())
    if lock["files"] != pinned["files"]:
        raise EnvironmentError("embedding_manifest_mismatch")
    for rel, expected in lock["files"].items():
        path = (root / rel).resolve()
        if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise EnvironmentError("embedding_integrity_error", rel)
    return lock


def verify_agentic_dependencies(config):
    import subprocess
    lock = json.loads(Path(__file__).with_name("agentic-dependencies.lock.json").read_text())
    program = "import json,importlib.metadata as m;print(json.dumps({n:m.version(n) for n in " + repr(list(lock)) + "}))"
    try:
        result = subprocess.run([config.python, "-I", "-c", program],capture_output=True,text=True,timeout=20,check=True)
        actual = json.loads(result.stdout)
    except Exception as exc:
        raise EnvironmentError("agentic_dependencies_unavailable", type(exc).__name__) from exc
    if actual != lock:
        raise EnvironmentError("agentic_dependency_version_mismatch")
    return actual


def verify_dependency_lock(config, filename):
    import subprocess
    lock = json.loads(Path(__file__).with_name(filename).read_text())
    program = "import json,importlib.metadata as m;print(json.dumps({n:m.version(n) for n in " + repr(list(lock)) + "}))"
    try:
        result = subprocess.run([config.python, "-I", "-c", program], capture_output=True, text=True, timeout=20, check=True)
        actual = json.loads(result.stdout)
    except Exception as exc:
        raise EnvironmentError("runtime_dependencies_unavailable", type(exc).__name__) from exc
    if actual != lock:
        raise EnvironmentError("runtime_dependency_version_mismatch", filename)
    return actual
