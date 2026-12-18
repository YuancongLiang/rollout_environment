"""JSONL sessions in network/PID/user/mount namespaces; no host fallback."""
from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import uuid

from ..config import RuntimeConfig
from ..errors import EnvironmentError
from ..util import atomic_json, canonical, digest, process_identity, write_evidence


class BwrapBackend:
    def __init__(self, config: RuntimeConfig):
        self.config = config
        if config.host_uid is not None and os.geteuid() != 0:
            raise EnvironmentError("launcher_identity_unavailable", "configured host identity requires an administrator runner")
        self._slots = asyncio.Semaphore(config.limits.max_concurrency)
        self._asset_checks = {}

    async def verify_assets(self, adapter):
        """Coalesce simultaneous starts only. Mutable deployments are checked again."""
        from ..assets import verify_assets
        check = self._asset_checks.get(adapter)
        if check is None or check.done():
            check = asyncio.create_task(asyncio.to_thread(verify_assets, self.config, adapter))
            self._asset_checks[adapter] = check
            def discard(task):
                if self._asset_checks.get(adapter) is task:
                    self._asset_checks.pop(adapter)
                if not task.cancelled():
                    task.exception()  # all waiters may have timed out
            check.add_done_callback(discard)
        return copy.deepcopy(await asyncio.shield(check))

    def capabilities(self):
        return dict(backend="bwrap", persistent_process="implemented", network="disabled",
                    request_deduplication="implemented", artifacts="implemented",
                    snapshot="not_implemented", pause="not_implemented", reconnect="not_implemented",
                    e2b="not_implemented", verification="see acceptance report; startup probes each session")

    async def open_session(self, adapter, *, episode_id=None, broker=None):
        if adapter not in {"bfcl_v4", "bfcl_v4_agentic", "tau3_banking", "tau_bench", "diagnostic"}:
            raise EnvironmentError("unsupported_adapter", adapter)
        start = time.monotonic()
        try:
            await asyncio.wait_for(self._slots.acquire(), self.config.limits.queue_seconds)
        except asyncio.TimeoutError as exc:
            raise EnvironmentError("queue_timeout") from exc
        session = None
        try:
            session = BwrapSession(self, adapter, episode_id or uuid.uuid4().hex, broker)
            session.timings["queue_seconds"] = time.monotonic() - start
            try:
                await asyncio.wait_for(session.start(), self.config.limits.startup_seconds)
            except asyncio.TimeoutError as exc:
                raise EnvironmentError("startup_timeout") from exc
            return session
        except BaseException:
            if session is not None:
                await session.close_session()
            else:
                self._slots.release()
            raise


class BwrapSession:
    def __init__(self, backend, adapter, episode_id, broker):
        if not episode_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in episode_id):
            raise ValueError("unsafe_episode_id")
        self.backend, self.config, self.adapter = backend, backend.config, adapter
        self.episode_id, self.broker = episode_id, broker
        self.root = Path(self.config.artifact_root).resolve() / episode_id
        self.root.mkdir(parents=True, exist_ok=False)
        self.root.chmod(0o700)
        self.work = self.root / "work"
        self.work.mkdir(mode=0o777)
        self.work.chmod(0o777)
        if self.config.host_uid is not None:
            # Only this episode directory is accessible to the launcher. The
            # host signing key remains in its parent and is never mounted.
            os.chown(self.root, self.config.host_uid, self.config.host_gid)
            os.chown(self.work, self.config.host_uid, self.config.host_gid)
        self.process = None
        self.closed = False
        self._closing = None
        self.cache = {}
        self.lock = asyncio.Lock()
        self.timings = {}
        self.failure = None
        self.tasks = []
        self.total_output = 0
        self.started = time.monotonic()
        self.rpc = (self.root / "requests.jsonl").open("w")
        self.stderr = (self.root / "worker.stderr.log").open("wb")

    def command(self):
        cfg, lim = self.config, self.config.limits
        py = Path(cfg.python).absolute()
        if not py.is_file() or not Path(cfg.bwrap).is_file():
            raise EnvironmentError("backend_unavailable", "python or bwrap missing")
        # Inspect interpreter without importing project/task code. A venv also needs its base runtime.
        info = subprocess.run([str(py), "-I", "-c", "import json,sys;print(json.dumps(dict(prefix=sys.prefix,base_prefix=sys.base_prefix,python=sys.version)))"],
                              capture_output=True, text=True, timeout=10, check=True)
        self.environment_info = json.loads(info.stdout)
        self.environment_info["executable"] = str(py)
        prefixes = sorted({self.environment_info["prefix"], self.environment_info["base_prefix"]})
        mounts = [(p, p) for p in prefixes if p not in {"/usr", "/usr/local"}]
        mounts += [(cfg.worker_source, "/app/rollout_environment"),
                   (cfg.verifier_source, "/app/rlvr_verifier")]
        command = [cfg.bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                   "--uid", "65534", "--gid", "65534", "--cap-drop", "ALL",
                   "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                   "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                   "--proc", "/proc", "--dev", "/dev",
                   "--symlink", "/usr/bin/which.debianutils", "/etc/alternatives/which",
                   "--size", str(lim.tmpfs_mb * 1024**2), "--tmpfs", "/tmp",
                   "--bind", str(self.work), "/work", "--chdir", "/work"]
        env = dict(PATH=f"{py.parent}:/usr/bin:/bin", HOME="/tmp", TMPDIR="/tmp",
                   PYTHONPATH="/app", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   ROLLOUT_ADAPTER=self.adapter, ROLLOUT_LIMITS=canonical(cfg.as_dict()["limits"]),
                   LITELLM_LOCAL_MODEL_COST_MAP="True", HF_HUB_OFFLINE="1")
        if self.adapter == "bfcl_v4_agentic" and cfg.embedding_source:
            mounts.append((cfg.embedding_source, "/assets/embedding"))
            command.extend(["--symlink", "/assets/embedding", "/work/all-MiniLM-L6-v2"])
            env.update(TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")
        if self.adapter == "tau_bench":
            tau = Path(cfg.tau_v2_source)
            if cfg.tau_custom_registry:
                mounts.append((str(Path(cfg.tau_custom_registry).resolve()), '/assets/tau_custom_tasks.json'))
                env.update(TAU_CUSTOM_REGISTRY='/assets/tau_custom_tasks.json',
                           TAU_CUSTOM_REGISTRY_SHA256=cfg.tau_custom_registry_sha256)
            # Trusted loader only. The candidate has native domain tools, no
            # filesystem/shell/eval tool in this fixed text/BM25 route.
            mounts.append((str(tau / "src/tau2"), "/app/tau2"))
            for name in ("benchmarks", "domains", "multilingual", "multilingual_extensions", "task_subsets", "judge_catalog"):
                mounts.append((str(tau / "data/tau2" / name), "/assets/tau2/" + name))
            env.update(TAU2_DATA_DIR="/assets", PYTHON_DOTENV_DISABLED="1", CUDA_VISIBLE_DEVICES="")
        if self.adapter == "tau3_banking":
            tau = Path(cfg.tau_source)
            mounts.append((str(tau / "src/tau2"), "/app/tau2"))
            data = tau / "data/tau2"
            banking = data / "domains/banking_knowledge"
            # Deliberately exclude tasks/, trajectories, annotations and evaluation goals.
            for name in ["documents", "prompts", "db.json"]:
                mounts.append((str(banking / name), f"/assets/tau2/domains/banking_knowledge/{name}"))
            mounts.append((str(data / "user_simulator"), "/assets/tau2/user_simulator"))
            env.update(TAU2_DATA_DIR="/assets", PATH=f"/node/node_modules/.bin:/system/usr/bin:{env['PATH']}",
                       LD_LIBRARY_PATH="/system/usr/lib/x86_64-linux-gnu", NODE_OPTIONS="--max-old-space-size=256")
            for src, dest in [(cfg.node_root, "/node"), (cfg.system_root, "/system")]:
                if Path(src).is_dir():
                    mounts.append((src, dest))
            # Nested srt uses a username lookup, never mount host passwd/home/secrets.
            passwd = self.root / "passwd"
            passwd.write_text("nobody:x:65534:65534:nobody:/tmp:/bin/sh\n")
            mounts.append((str(passwd), "/etc/passwd"))
        for src, dest in mounts:
            if not Path(src).exists():
                raise EnvironmentError("asset_missing", src)
            command.extend(["--ro-bind", str(Path(src).resolve()), dest])
        for key, value in env.items():
            command.extend(["--setenv", key, value])
        # prlimit avoids unsafe preexec_fn in a threaded training process.
        return ["/usr/bin/prlimit", f"--as={lim.address_space_mb * 1024**2}",
                f"--cpu={lim.cpu_seconds}", f"--fsize={lim.file_mb * 1024**2}",
                "--core=0", "--nofile=256", "--", *command, "--", str(py),
                "-u", "-m", "rollout_environment.worker"]

    async def start(self):
        start = time.monotonic()
        self.asset_versions = await self.backend.verify_assets(self.adapter)
        command = await asyncio.to_thread(self.command)
        identity = {}
        if self.config.host_uid is not None:
            identity = dict(user=self.config.host_uid, group=self.config.host_gid, extra_groups=[])
        self.environment_info["launcher_host_uid"] = self.config.host_uid if identity else os.geteuid()
        self.environment_info["launcher_host_gid"] = self.config.host_gid if identity else os.getegid()
        self.process = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    limit=self.config.limits.max_message_bytes + 1, start_new_session=True, **identity)
        self.identity = process_identity(self.process.pid)
        self.tasks = [asyncio.create_task(self._drain_stderr()), asyncio.create_task(self._monitor())]
        await self.request("ping", request_id="startup", _timeout=self.config.limits.startup_seconds)
        self.timings["startup_seconds"] = time.monotonic() - start
        await write_evidence(self._save_session)

    def _save_session(self):
        atomic_json(self.root / "session.json", dict(episode_id=self.episode_id, adapter=self.adapter,
                    backend="bwrap", pid=self.process.pid if self.process else None,
                    process_identity=getattr(self, "identity", None), closed=self.closed,
                    failure=self.failure, timings=self.timings, environment=getattr(self, "environment_info", {}), asset_versions=getattr(self, "asset_versions", {}), capabilities=self.backend.capabilities()))

    async def _drain_stderr(self):
        while chunk := await self.process.stderr.read(16384):
            self.total_output += len(chunk)
            self.stderr.write(chunk[:max(0, self.config.limits.max_output_bytes - self.stderr.tell())])
            self.stderr.flush()
            if self.total_output > self.config.limits.max_output_bytes:
                self.failure = "output_budget_exceeded"
                self._kill()
                return

    def _usage(self):
        # Kernel /proc reports descendants by PPid, including shell grandchildren.
        table = {}
        owned, pending = set(), [self.process.pid]
        while pending:
            pid = pending.pop()
            if pid in owned:
                continue
            owned.add(pid)
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                table[pid] = (int(fields[1]), int(fields[21]), int(fields[11]) + int(fields[12]))
                for children in Path(f"/proc/{pid}/task").glob("*/children"):
                    with contextlib.suppress(OSError):
                        pending.extend(int(p) for p in children.read_text().split())
            except (OSError, ValueError, IndexError):
                continue
        rss = sum(table.get(pid, (0, 0, 0))[1] for pid in owned) * os.sysconf("SC_PAGE_SIZE")
        cpu = sum(table.get(pid, (0, 0, 0))[2] for pid in owned) / os.sysconf("SC_CLK_TCK")
        size = 0
        for path in self.work.rglob("*"):
            with contextlib.suppress(OSError):
                if not path.is_symlink() and path.is_file():
                    size += path.stat().st_size
        return len(owned), rss, cpu, size

    async def _monitor(self):
        lim = self.config.limits
        while self.process.returncode is None:
            await asyncio.sleep(0.1)
            reason = None
            if time.monotonic() - self.started > lim.episode_seconds:
                self.failure = "episode_timeout"
                self._kill()
                return
            count, rss, cpu, size = await asyncio.to_thread(self._usage)
            if count > lim.max_processes:
                reason = "process_budget_exceeded"
            if rss > lim.memory_mb * 1024**2:
                reason = "memory_budget_exceeded"
            if cpu > lim.cpu_seconds:
                reason = "cpu_budget_exceeded"
            if size > lim.workspace_mb * 1024**2:
                reason = "workspace_budget_exceeded"
            if reason:
                self.failure = reason
                self._kill()
                return

    def _kill(self):
        if self.process and self.process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)

    async def _send(self, message):
        data = (json.dumps(message, ensure_ascii=False, allow_nan=False) + "\n").encode()
        if len(data) > self.config.limits.max_message_bytes:
            raise EnvironmentError("request_too_large")
        self.process.stdin.write(data)
        await self.process.stdin.drain()

    async def _read(self):
        try:
            line = await self.process.stdout.readline()
        except (ValueError, asyncio.LimitOverrunError) as exc:
            raise EnvironmentError("response_too_large", uncertain=True) from exc
        if not line:
            raise EnvironmentError(self.failure or "worker_exited", uncertain=True)
        self.total_output += len(line)
        if self.total_output > self.config.limits.max_output_bytes:
            raise EnvironmentError("output_budget_exceeded", uncertain=True)
        return json.loads(line)

    async def request(self, action, *, request_id, _timeout=None, **payload):
        if not isinstance(request_id, str) or not request_id or len(request_id) > 160:
            raise ValueError("invalid_request_id")
        value = dict(action=action, payload=payload)
        fingerprint = digest(value)
        async with self.lock:
            if time.monotonic() - self.started > self.config.limits.episode_seconds:
                self.failure = "episode_timeout"
                self._kill()
            if self.closed or self.failure:
                raise EnvironmentError(self.failure or "session_closed")
            if request_id in self.cache:
                old_hash, result = self.cache[request_id]
                if old_hash != fingerprint:
                    raise EnvironmentError("request_id_conflict")
                return copy.deepcopy(result)
            if len(self.cache) >= self.config.limits.max_requests:
                raise EnvironmentError("request_budget_exceeded")
            start = time.monotonic()
            timeout = _timeout or self.config.limits.request_seconds
            async def exchange():
                await self._send(dict(type="request", request_id=request_id, **value))
                while True:
                    reply = await self._read()
                    if reply.get("request_id") != request_id:
                        raise EnvironmentError("response_id_mismatch", uncertain=True)
                    if reply.get("type") == "model_request":
                        if not self.broker:
                            raise EnvironmentError("model_broker_unavailable", reply.get("purpose"))
                        # Broker runs in the trusted process; worker never receives credentials.
                        reserve = self.config.limits.model_seconds
                        self._request_deadline += reserve
                        broker_start = time.monotonic()
                        try:
                            response = await asyncio.wait_for(self.broker(reply["purpose"], reply["payload"]),
                                                              self.config.limits.model_seconds)
                        except asyncio.TimeoutError as exc:
                            raise EnvironmentError("search_timeout" if reply["purpose"] in {"search", "fetch"} else "model_timeout", reply["purpose"], uncertain=True) from exc
                        finally:
                            self._request_deadline -= reserve - (time.monotonic() - broker_start)
                        await self._send(dict(type="model_response", request_id=request_id,
                                              call_id=reply["call_id"], response=response))
                        continue
                    if reply.get("type") != "response":
                        raise EnvironmentError("invalid_protocol_frame", uncertain=True)
                    if not reply.get("ok"):
                        raise EnvironmentError(reply.get("code", "worker_error"), reply.get("detail", ""),
                                               uncertain=reply.get("uncertain", False))
                    return reply["result"]
            try:
                # Model RPCs are part of Banking requests; allow their separately bounded time.
                # The outer episode watchdog remains active during these calls.
                result = await self._exchange_with_budget(exchange, timeout)
            except BaseException as exc:
                self.failure = exc.code if isinstance(exc, EnvironmentError) else ("cancelled" if isinstance(exc, asyncio.CancelledError) else "request_timeout" if isinstance(exc, asyncio.TimeoutError) else "transport_error")
                self.rpc.write(canonical(dict(request_id=request_id, action=action, state="uncertain", error=self.failure)) + "\n")
                self.rpc.flush()
                await self.close_session()
                if isinstance(exc, (EnvironmentError, asyncio.CancelledError)):
                    raise
                raise EnvironmentError(self.failure, type(exc).__name__, uncertain=True) from exc
            self.cache[request_id] = (fingerprint, result)
            elapsed = time.monotonic() - start
            self.timings.setdefault("requests", []).append(dict(request_id=request_id, seconds=elapsed))
            self.rpc.write(canonical(dict(request_id=request_id, action=action, payload_hash=fingerprint,
                                           state="confirmed", elapsed_seconds=elapsed)) + "\n")
            self.rpc.flush()
            return copy.deepcopy(result)

    async def _exchange_with_budget(self, exchange, timeout):
        # Time outside broker waits has its own request budget (implemented by extending deadline).
        self._request_deadline = time.monotonic() + timeout
        task = asyncio.create_task(exchange())
        try:
            while not task.done():
                remaining = self._request_deadline - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError()
                await asyncio.wait({task}, timeout=min(remaining, 0.1))
            return await task
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def read_artifact(self, relative_path):
        path = (self.work / relative_path).resolve()
        if not path.is_relative_to(self.work.resolve()) or not path.is_file():
            raise EnvironmentError("invalid_artifact_path")
        if path.stat().st_size > self.config.limits.file_mb * 1024**2:
            raise EnvironmentError("artifact_too_large")
        return path.read_bytes()

    async def close_session(self):
        if self._closing is None:
            self.closed = True
            self._closing = asyncio.create_task(self._close())
        elif self._closing.done():
            return
        try:
            await asyncio.shield(self._closing)
        except asyncio.CancelledError:
            await self._closing
            raise

    async def _close(self):
        # File or metadata failures must not exhaust capacity. Every caller
        # joins the same cleanup, including cancellation during process.wait().
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(self.backend._slots.release)
            cleanup.callback(shutil.rmtree, self.work, ignore_errors=True)
            cleanup.callback(self.stderr.close)
            cleanup.callback(self.rpc.close)
            try:
                self._kill()
                if self.process:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self.process.wait(), 5)
            finally:
                for task in self.tasks:
                    task.cancel()
                await asyncio.gather(*self.tasks, return_exceptions=True)
            await asyncio.to_thread(self._save_session)
