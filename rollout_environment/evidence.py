"""Host attestation for non-deterministic simulator/retrieval observations."""
import hashlib
import hmac
import os
import tempfile
from pathlib import Path

from .util import canonical


class EvidenceSigner:
    def __init__(self, artifact_root):
        root = Path(artifact_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / ".evidence-key"
        if not self.path.exists():
            # Publish only a fully written key. Concurrent actors must never
            # read a zero-length file or overwrite the winner's key.
            with tempfile.NamedTemporaryFile(dir=root) as key:
                key.write(os.urandom(32))
                key.flush()
                os.fsync(key.fileno())
                try:
                    os.link(key.name, self.path)
                except FileExistsError:
                    pass
        self.key = self.path.read_bytes()
        if len(self.key) != 32 or self.path.stat().st_mode & 0o077:
            raise ValueError("insecure_evidence_key")

    def sign(self, trajectory):
        if "attestation" in trajectory:
            raise ValueError("already_signed")
        return {**trajectory, "attestation": hmac.new(self.key, canonical(trajectory).encode(), hashlib.sha256).hexdigest()}

    def verify(self, trajectory):
        body = {k: v for k, v in trajectory.items() if k != "attestation"}
        expected = hmac.new(self.key, canonical(body).encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, str(trajectory.get("attestation", ""))):
            raise ValueError("untrusted_banking_evidence_or_agentic_evidence")
        return body
