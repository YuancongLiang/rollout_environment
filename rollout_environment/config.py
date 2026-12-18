from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import sys

from .errors import EnvironmentError

PROJECT = Path(__file__).resolve().parents[1]
BFCL_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
TAU_COMMIT = "fc0055dc4e0a316c3f83133267fbd6faaa770992"


@dataclass(frozen=True)
class Limits:
    max_concurrency: int = 4
    queue_seconds: float = 30
    startup_seconds: float = 60
    request_seconds: float = 30
    model_seconds: float = 120
    episode_seconds: float = 900
    memory_mb: int = 1024
    address_space_mb: int = 4096
    cpu_seconds: int = 600
    max_processes: int = 64
    file_mb: int = 32
    workspace_mb: int = 128
    tmpfs_mb: int = 128
    max_message_bytes: int = 32 * 1024 * 1024
    max_output_bytes: int = 64 * 1024 * 1024
    max_requests: int = 4096
    max_agent_steps: int = 200

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid_limit:{name}")
            if (not name.endswith("seconds") or name == "cpu_seconds") and type(value) is not int:
                raise ValueError(f"integer_limit_required:{name}")


@dataclass(frozen=True)
class RuntimeConfig:
    backend: str = "bwrap"
    python: str = sys.executable
    bwrap: str = "/usr/bin/bwrap"
    # Optional host identity for a rootless launcher. In-sandbox identity remains 65534.
    host_uid: int | None = None
    host_gid: int | None = None
    worker_source: str = str(PROJECT / "rollout_environment")
    verifier_source: str = "/mnt/nfs_shared/milu/rlvr_verifier/rlvr_verifier"
    embedding_source: str | None = None
    tau_source: str = str(PROJECT / "vendor/tau2-bench")
    tau_v2_source: str = str(PROJECT / "vendor/tau2-bench-v2.0.0")
    tau_custom_registry: str | None = None
    tau_custom_registry_sha256: str | None = None
    node_root: str = str(PROJECT / "runtime/node")
    system_root: str = str(PROJECT / "runtime/system")
    artifact_root: str = "/mnt/nfs_shared/datasets/scaffold/rollout_environment_20261102/runs"
    limits: Limits = field(default_factory=Limits)

    def __post_init__(self):
        if self.backend != "bwrap":
            raise EnvironmentError("unsupported_backend", self.backend)
        if bool(self.tau_custom_registry) != bool(self.tau_custom_registry_sha256):
            raise ValueError("tau_custom_registry_path_and_sha256_required_together")
        if self.tau_custom_registry_sha256 is not None and (
                len(self.tau_custom_registry_sha256) != 64 or
                any(c not in '0123456789abcdef' for c in self.tau_custom_registry_sha256)):
            raise ValueError("invalid_tau_custom_registry_sha256")
        if (self.host_uid is None) != (self.host_gid is None):
            raise ValueError("host_uid_and_gid_required_together")
        for name in ("host_uid", "host_gid"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"invalid_host_identity:{name}")
        if isinstance(self.limits, dict):
            object.__setattr__(self, "limits", Limits(**self.limits))

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)
