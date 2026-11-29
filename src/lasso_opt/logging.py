import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def write_artifact(path, write, mode="w"):
    """Commit one artifact after its writer has completed successfully."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode, dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def write_json(path, value):
    write_artifact(path, lambda stream: json.dump(value, stream, indent=2, allow_nan=False))


def write_csv(path, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    write_artifact(path, write)


def write_npz(path, **arrays):
    write_artifact(path, lambda stream: np.savez_compressed(stream, **arrays), mode="wb")
