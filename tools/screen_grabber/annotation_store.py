import json
from pathlib import Path
from typing import Protocol


def patient_key(project_id, patient_id):
    return f"{project_id}/{patient_id}"


class AnnotationStore(Protocol):
    def handled_keys(self): ...
    def save_approved(self, record): ...
    def save_skipped(self, record): ...


class JsonLinesAnnotationStore:
    def __init__(self, approved_path: Path, skipped_path: Path):
        self.approved_path = Path(approved_path)
        self.skipped_path = Path(skipped_path)
        self.approved_path.parent.mkdir(parents=True, exist_ok=True)

    def _read(self, path):
        if not path.exists():
            return []
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        return records

    def load_approved(self):
        return self._read(self.approved_path)

    def load_skipped(self):
        return self._read(self.skipped_path)

    def handled_keys(self):
        records = self.load_approved() + self.load_skipped()
        return {
            patient_key(record["project_id"], record["patient_id"])
            for record in records
        }

    def _append(self, path, record):
        key = patient_key(record["project_id"], record["patient_id"])
        existing = self.handled_keys()
        if key in existing:
            return False
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        return True

    def save_approved(self, record):
        return self._append(self.approved_path, record)

    def save_skipped(self, record):
        return self._append(self.skipped_path, record)
