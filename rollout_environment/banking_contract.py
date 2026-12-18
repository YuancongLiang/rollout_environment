"""Banking task projection: evaluation goals never enter generation context."""
import copy
import json
from pathlib import Path
import re

from .config import TAU_COMMIT
from .util import digest

SUPPORTED_RETRIEVAL = {"terminal_use", "bm25", "bm25_grep", "grep_only"}
VERIFIER = dict(id="tau3_banking", version="1", params={"evaluation_type": "all"})


def load_task(source, task_id, retrieval="terminal_use", seed=300):
    if not re.fullmatch(r"task_[0-9]{3}", task_id):
        raise ValueError("invalid_banking_task_id")
    raw = json.loads((Path(source) / "data/tau2/domains/banking_knowledge/tasks" / (task_id + ".json")).read_text())
    task = {k: copy.deepcopy(raw.get(k)) for k in ["id", "user_scenario", "initial_state", "user_tools"]}
    task.update(schema="tau3_banking_task_v1", source_commit=TAU_COMMIT, retrieval_config=retrieval, seed=seed)
    validate_task(task)
    gold = dict(schema="tau3_banking_ground_truth_v1", source_commit=TAU_COMMIT,
                task_hash=digest(task), task=raw)
    return task, gold


def validate_task(task):
    fields = {"id", "user_scenario", "initial_state", "user_tools", "schema", "source_commit", "retrieval_config", "seed"}
    if not isinstance(task, dict) or set(task) != fields or task["schema"] != "tau3_banking_task_v1" or task["source_commit"] != TAU_COMMIT:
        raise ValueError("invalid_banking_task")
    if task["retrieval_config"] not in SUPPORTED_RETRIEVAL:
        raise ValueError("unsupported_retrieval_config")
    if type(task["seed"]) is not int or not re.fullmatch(r"task_[0-9]{3}", task["id"]):
        raise ValueError("invalid_banking_identity")
    if not isinstance(task["user_scenario"], dict):
        raise ValueError("banking_user_scenario_required")
    return copy.deepcopy(task)
