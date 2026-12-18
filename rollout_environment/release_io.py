"""Read-only current release lookup; never combines interactive and single pools."""
import importlib.util
import json
from pathlib import Path


class ReleaseReader:
    def __init__(self, current, *, index_key="bfcl_v4_current_index"):
        self.root = Path(current).resolve()
        self.layout = json.loads((self.root / "metadata/layout.json").read_text())
        module_spec = importlib.util.spec_from_file_location("release_layout_support", self.root / "metadata/layout_support.py")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        self.release_path = lambda logical: module.release_path(self.root, logical)
        self.report = json.loads(self.release_path("metadata/report.json").read_text())
        self.index = json.loads(self.release_path(self.report[index_key]).read_text())
        self.tables = {}

    def read(self, locator):
        import pyarrow.parquet as pq
        file = locator["file"]
        if file not in self.tables:
            self.tables[file] = pq.read_table(self.release_path(file))
        row = self.tables[file].slice(locator["row"], 1).to_pylist()[0]
        audit = json.loads(row["audit"]) if isinstance(row.get("audit"), str) else row.get("audit", {})
        if row.get("sample_id", audit.get("sample_id")) != locator["sample_id"]:
            raise ValueError("current_index_sample_id_mismatch")
        return row

    def locate(self, source_id):
        matches = [r for r in self.index if r["source_id"] == source_id]
        if len(matches) != 1:
            raise ValueError("ambiguous_or_missing_source_id")
        return matches[0]
