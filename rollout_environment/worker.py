"""Transport envelope around existing task services. Only executed inside bwrap."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys

from .util import canonical

INPUT, OUTPUT = sys.stdin, sys.stdout
LIMITS = json.loads(os.environ["ROLLOUT_LIMITS"])
CURRENT_ID = None
MODEL_COUNTER = 0


def send(frame):
    data = json.dumps(frame, ensure_ascii=False, allow_nan=False, default=str) + "\n"
    if len(data.encode()) > LIMITS["max_message_bytes"]:
        raise ValueError("response_too_large")
    OUTPUT.write(data)
    OUTPUT.flush()


def broker(purpose, payload):
    global MODEL_COUNTER
    MODEL_COUNTER += 1
    call_id = str(MODEL_COUNTER)
    send(dict(type="model_request", request_id=CURRENT_ID, call_id=call_id, purpose=purpose, payload=payload))
    line = INPUT.readline(LIMITS["max_message_bytes"] + 1)
    if not line.endswith("\n"):
        raise RuntimeError("invalid_model_frame")
    response = json.loads(line)
    if (response.get("type"), response.get("request_id"), response.get("call_id")) != ("model_response", CURRENT_ID, call_id):
        raise RuntimeError("model_response_id_mismatch")
    return response["response"]


def bfcl_service():
    # Reuse the existing pinned decoder, official instances, executor and checker unchanged.
    from rlvr_verifier import bfcl_worker as w
    w.LANGUAGE, w.RETURN_FORMAT, w.MODEL_STYLE, w.DECODER, w.UTILS, w.RELEVANCE = w.initialize_official()
    return lambda action, payload: w.handle(dict(action=action, **payload))


def diagnostics(action, payload):
    # Explicit diagnostic adapter, never accepts training rows or evaluates model code.
    if action == "write":
        path = Path("/work") / "test.txt"
        path.write_text(payload["text"])
        return {"path": "test.txt"}
    if action == "sleep":
        import time
        time.sleep(payload["seconds"])
        return {}
    if action == "crash":
        os._exit(17)
    if action == "child":
        import subprocess
        child = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(3600)"])
        return {"pid": child.pid}
    if action == "large":
        return {"text": "x" * payload["size"]}
    if action == "isolation":
        import socket
        return dict(uid=os.getuid(), host_home_exists=Path("/root").exists(),
                    datasets_exists=Path("/mnt/nfs_shared/datasets").exists(),
                    net_interfaces=socket.if_nameindex())
    raise ValueError("unknown_diagnostic_action")


def main():
    global CURRENT_ID
    adapter = os.environ["ROLLOUT_ADAPTER"]
    # Keep even library imports off protocol stdout.
    with contextlib.redirect_stdout(sys.stderr):
        if adapter == "bfcl_v4":
            service = bfcl_service()
        elif adapter == "bfcl_v4_agentic":
            from .agentic_service import AgenticService
            service = AgenticService(broker).handle
        elif adapter == "tau_bench":
            from .tau_service import TauService
            service = TauService(broker).handle
        elif adapter == "tau3_banking":
            from .banking_service import BankingService
            service = BankingService(broker).handle
        else:
            service = diagnostics
    cache = {}
    for line in INPUT:
        if len(line.encode()) > LIMITS["max_message_bytes"]:
            raise ValueError("request_too_large")
        request = json.loads(line)
        CURRENT_ID = request["request_id"]
        fingerprint = hashlib.sha256(canonical(request).encode()).hexdigest()
        if CURRENT_ID in cache:
            old_hash, result = cache[CURRENT_ID]
            if old_hash != fingerprint:
                send(dict(type="response", request_id=CURRENT_ID, ok=False, code="request_id_conflict"))
            else:
                send(result)
            continue
        if len(cache) >= LIMITS["max_requests"]:
            raise ValueError("request_budget_exceeded")
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = dict(adapter=adapter, protocol="rollout_jsonl_v1") if request["action"] == "ping" else service(request["action"], request["payload"])
            frame = dict(type="response", request_id=CURRENT_ID, ok=True, result=result)
        except Exception as exc:
            frame = dict(type="response", request_id=CURRENT_ID, ok=False, code="task_service_error",
                         detail=type(exc).__name__ + ":" + str(exc)[:2000], uncertain=True)
        cache[CURRENT_ID] = (fingerprint, frame)
        try:
            send(frame)
        except ValueError:
            send(dict(type="response", request_id=CURRENT_ID, ok=False, code="response_too_large", uncertain=True))
            return


if __name__ == "__main__":
    main()
