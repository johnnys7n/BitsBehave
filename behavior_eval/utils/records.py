"""JSON Lines records and file digests shared by all workflows."""

import hashlib
import json


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_records(run, name, rows):
    if not run.done(name):
        with run.stage(name) as pending:
            if run.primary:
                with pending.open("w", encoding="utf8") as stream:
                    for row in rows:
                        write_row(stream, row)
