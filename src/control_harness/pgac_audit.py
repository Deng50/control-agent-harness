"""Append-only replay evidence. A checkpoint owns exactly one hashed file prefix."""
import hashlib
import json
import os

from .contracts import ContractError


class ReplayDomainAudit:
    filename = "replay-domain.jsonl"

    def __init__(self, root, log, resume_root=None):
        self.path = root / self.filename
        self.digest = hashlib.sha256()
        self.size = 0
        self.path.touch(exist_ok=False)
        if not log:
            return
        cursor = log[-1].get("replay_domain_cursor")
        if cursor is not None:
            source = resume_root / self.filename
            if (source.resolve() != source.absolute() or not source.is_file() or type(cursor.get("bytes")) is not int
                    or not 0 < cursor["bytes"] <= source.stat().st_size):
                raise ContractError("Missing or truncated checkpoint replay domain audit")
            with source.open("rb") as reader, self.path.open("ab") as writer:
                while self.size < cursor["bytes"]:
                    chunk = reader.read(min(1024*1024, cursor["bytes"]-self.size))
                    if not chunk:
                        raise ContractError("Replay domain audit ended before its committed checkpoint prefix")
                    self._write(writer, chunk)
                self._sync(writer)
            if self.cursor() != cursor:
                raise ContractError("Replay domain audit prefix differs from the checkpoint")
        else:
            # Legacy checkpoints kept all starts in the epoch log. Migrate only this new run.
            for row in log:
                batches = row.pop("replay_domain_batches", None)
                probe = row.pop("training_probe_domain", None)
                if batches is not None:
                    for batch, record in enumerate(batches):
                        self.append(row["epoch"], batch, record)
                    if probe is not None:
                        self.append(row["epoch"], "fixed_probe", probe)
                        row.update(training_probe_domain_draws=probe["draws"], training_probe_domain_rejected=len(probe["rejected"]))
                    row["replay_domain_cursor"] = self.commit()

    def _write(self, writer, data):
        writer.write(data)
        self.size += len(data)
        self.digest.update(data)

    @staticmethod
    def _sync(writer):
        writer.flush()
        os.fsync(writer.fileno())

    def append(self, epoch, batch, audit):
        record = {"epoch":epoch, "batch":batch, **audit}
        data = (json.dumps(record, ensure_ascii=False, separators=(",",":"), allow_nan=False) + "\n").encode("utf-8")
        with self.path.open("ab") as writer:
            self._write(writer,data)

    def cursor(self):
        return {"bytes":self.size,"sha256":self.digest.hexdigest()}

    def commit(self):
        with self.path.open("ab") as writer:
            self._sync(writer)
        return self.cursor()
