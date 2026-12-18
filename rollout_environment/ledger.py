"""Transactional batch checkpoint ledger; never an ingestion/database writer."""
from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import time

from .util import canonical, process_identity


class Ledger:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS attempts (
                sample_id TEXT NOT NULL, task_hash TEXT NOT NULL, config_hash TEXT NOT NULL,
                attempt INTEGER NOT NULL, state TEXT NOT NULL, pid INTEGER NOT NULL,
                identity TEXT, episode_id TEXT, artifact TEXT, updated REAL NOT NULL,
                PRIMARY KEY(sample_id,task_hash,config_hash,attempt))''')

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def claim(self, sample_id, task_hash, config_hash):
        key = (str(sample_id), task_hash, config_hash)
        with self.connection() as db:
            rows = db.execute("SELECT * FROM attempts WHERE sample_id=? AND task_hash=? AND config_hash=? ORDER BY attempt DESC", key).fetchall()
            if rows:
                row = dict(rows[0])
                if row["state"] == "completed":
                    if not row["artifact"] or not Path(row["artifact"]).is_file():
                        raise ValueError("completed_ledger_artifact_missing")
                    return dict(action="skip", **row)
                if row["state"] == "running" and row["identity"] == process_identity(row["pid"]):
                    return dict(action="busy", **row)
                if row["state"] == "running":
                    db.execute("UPDATE attempts SET state='interrupted', updated=? WHERE sample_id=? AND task_hash=? AND config_hash=? AND attempt=?",
                               (time.time(), *key, row["attempt"]))
            attempt = rows[0]["attempt"] + 1 if rows else 1
            db.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?,?)", (*key, attempt, "running", os.getpid(), process_identity(os.getpid()), None, None, time.time()))
            return dict(action="run", sample_id=key[0], task_hash=task_hash, config_hash=config_hash, attempt=attempt)

    def finish(self, claim, record):
        if any(str(record[k]) != str(claim[k]) for k in ("sample_id", "task_hash", "attempt")):
            raise ValueError("ledger_record_identity_mismatch")
        scored = (record.get("score") or {}).get("status") in {"pass", "fail"}
        state = "completed" if record["status"] in {"completed", "truncated"} and scored else "error"
        self._settle(claim, state, record["episode_id"], record["artifact"])

    def abandon(self, claim, *, cancelled, record=None):
        record = record or {}
        self._settle(claim, "interrupted" if cancelled else "error",
                     record.get("episode_id"), record.get("artifact"))

    def _settle(self, claim, state, episode_id, artifact):
        key = tuple(claim[k] for k in ["sample_id", "task_hash", "config_hash", "attempt"])
        with self.connection() as db:
            changed = db.execute("UPDATE attempts SET state=?,episode_id=?,artifact=?,updated=? WHERE sample_id=? AND task_hash=? AND config_hash=? AND attempt=? AND state='running' AND pid=? AND identity=?",
                (state, episode_id, artifact, time.time(), *key, os.getpid(), process_identity(os.getpid()))).rowcount
            if changed != 1:
                raise ValueError("ledger_claim_not_owned")

    def export(self, path):
        with self.connection() as db:
            rows = [dict(r) for r in db.execute("SELECT * FROM attempts ORDER BY sample_id,attempt")]
        Path(path).write_text("".join(canonical(r) + "\n" for r in rows))
