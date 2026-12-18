import asyncio
import hashlib
import json
import os
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as f:
        f.write(canonical(value) + "\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


async def write_evidence(writer, *args):
    """Finish the write before the caller can mutate a cancelled episode."""
    task = asyncio.create_task(asyncio.to_thread(writer, *args))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


def append_step(path, step):
    """A crash may leave an unterminated last line. Only complete lines are confirmed."""
    with path.open("ab") as stream:
        stream.write((canonical(step) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def process_identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() + ":" + stat[19]
    except (OSError, IndexError):
        return None
