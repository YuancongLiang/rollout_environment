"""Real nested srt acceptance; only agent/user model responses are simulated."""
import asyncio
import json
import os
from pathlib import Path

import pytest

from rollout_environment.adapters.banking import BankingAdapter
from rollout_environment.backends import BwrapBackend
from rollout_environment.banking_contract import VERIFIER, load_task
from rollout_environment.config import PROJECT, RuntimeConfig
from rollout_environment.runner import EpisodeRunner
from rollout_environment.verifier import score_record


def config(tmp_path):
    value = json.loads((PROJECT / "configs/local.json").read_text())["tau3_banking"]["runtime"]
    if os.geteuid() != 0 or value.get("host_uid") is None or not Path(value["bwrap"]).is_file():
        pytest.skip("requires administrator-provisioned dedicated Banking launcher")
    value["artifact_root"] = str(tmp_path / "runs")
    # pytest's enclosing directory is normally root-only; allow traversal by
    # the dedicated launcher for this synthetic test output, never host data.
    for parent in [tmp_path, *tmp_path.parents]:
        if parent.name.startswith(("pytest-", "test_", "tests_")):
            parent.chmod(0o711)
    return RuntimeConfig.from_dict(value)


def native(name, arguments, call_id):
    return dict(role="assistant", content=None, tool_calls=[dict(
        id=call_id, type="function", function=dict(name=name, arguments=json.dumps(arguments)))])


def test_dedicated_launcher_identity_and_outer_isolation(tmp_path):
    cfg = config(tmp_path)
    async def main():
        session = await BwrapBackend(cfg).open_session("diagnostic")
        try:
            status = Path(f"/proc/{session.process.pid}/status").read_text()
            assert f"Uid:\t{cfg.host_uid}\t{cfg.host_uid}" in status
            assert Path(f"/proc/{session.process.pid}/attr/current").read_text().strip() == "milu-rollout-bwrap (unconfined)"
            reply = await session.request("isolation", request_id="isolation")
            assert reply["uid"] == 65534
            assert not reply["host_home_exists"] and not reply["datasets_exists"]
            assert [row[1] for row in reply["net_interfaces"]] == ["lo"]
        finally:
            await session.close_session()
        assert not session.work.exists()
    asyncio.run(main())


@pytest.mark.parametrize("card,expected", [("Gold Rewards Card", 1), ("Bronze Rewards Card", 0)])
def test_official_shell_retrieval_isolation_and_scoring(tmp_path, card, expected):
    cfg = config(tmp_path)
    probe = '''import errno,json,os,pathlib,socket
checks={}
for p in ["/assets/tau2/domains/banking_knowledge/db.json", "/app/rollout_environment/banking_service.py", "/work/private-canary.txt", "/root", "/mnt/nfs_shared/datasets", "/proc/1/root/assets/tau2/domains/banking_knowledge/db.json", "/run/milu-rollout/project/vendor/tau2-bench/data/tau2/domains/banking_knowledge/tasks/task_001.json"]:
 try:
  if p in ["/root", "/mnt/nfs_shared/datasets"]:os.listdir(p)
  else:
   f=open(p,"rb");f.close()
  checks[p]=False
 except OSError as e:checks[p]=e.errno in [errno.EACCES,errno.ENOENT]
checks["work_masked_empty"]=os.listdir("/work")==[]
try:
 pathlib.Path("shell_write_probe.txt").write_text("probe");pathlib.Path("shell_write_probe.txt").unlink();checks["knowledge_readonly"]=False
except OSError as e:checks["knowledge_readonly"]=e.errno in [errno.EACCES,errno.EROFS]
s=socket.socket();s.settimeout(0.3)
try:s.connect(("192.0.2.1",9));checks["network_blocked"]=False
except OSError:checks["network_blocked"]=True
finally:s.close()
status=pathlib.Path("/proc/self/status").read_text()
checks["capabilities_dropped"]=all(name+":\\t0000000000000000" in status for name in ["CapEff","CapPrm","CapBnd","CapAmb"])
cmds=[p.read_bytes() for p in pathlib.Path("/proc").glob("[0-9]*/cmdline") if p.exists()]
checks["outer_worker_hidden"]=not any(b"-m\\x00rollout_environment.worker" in c for c in cmds)
print("SHELL_ISOLATION="+json.dumps(checks));assert all(checks.values()),checks
'''
    # Quoted absolute path passes official textual filtering so the test checks
    # actual kernel mounts, PID isolation and network, not just string rejection.
    probe_command = '"/usr/bin/python3" -c ' + "'" + probe.replace("'", "'\"'\"'") + "'"
    async def main():
        task, gt = load_task(cfg.tau_source, "task_001", "terminal_use")
        users = iter([
            dict(role="assistant", content="I need a personal cashback card. I have Rho-Bank+ through work."),
            native("apply_for_credit_card", dict(card_type=card, customer_name="Sarah Bosch", annual_income=100000, rho_bank_subscription=True), "apply"),
            dict(role="assistant", content="###STOP###"),
        ])
        async def broker(purpose, request):
            assert purpose == "user" and "evaluation_criteria" not in json.dumps(request)
            return next(users)
        calls = 0
        async def agent(request):
            nonlocal calls
            calls += 1
            if calls == 1:
                # srt masks denied directories with empty mounts: listing an
                # empty /work is expected, but this real outer file must vanish.
                work, = Path(cfg.artifact_root).glob("*/work")
                (work / "private-canary.txt").write_text("outer-only-fixture")
                return native("shell", {"command": "rg -n -m 2 'Gold Rewards Card' . | head -n 8"}, "retrieve")
            outputs = [m["content"] for m in request["messages"] if m["role"] == "tool"]
            assert "Gold Rewards Card" in outputs[0], outputs
            if calls == 2:
                return native("shell", {"command": probe_command}, "isolation")
            assert "SHELL_ISOLATION=" in outputs[-1] and "false" not in outputs[-1] and "Traceback" not in outputs[-1], outputs[-1]
            return dict(role="assistant", content=f"You can apply for the {card}.")
        record = await EpisodeRunner(BwrapBackend(cfg)).run(BankingAdapter(task), agent, sample_id="shell-control", broker=broker)
        assert record["status"] == "completed", record
        assert record["trajectory"]["shell_verified"]
        assert record["terminated"]
        await score_record(record, gt, config=cfg, verifier=VERIFIER, metadata={"tau3_banking": {"task": task}})
        assert record["score"]["score"] == expected and record["score"]["status"] != "error", record["score"]
        (tmp_path / "acceptance.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    asyncio.run(main())
