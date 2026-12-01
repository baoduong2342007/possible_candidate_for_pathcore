"""Small deterministic provenance helpers."""

import hashlib
import json
import os
from pathlib import Path


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return Path(path).is_file() and json.loads(Path(path).read_text(encoding="utf-8"))


def implementation_digest():
    # Include the already-published candidate reused by this study.
    project = Path(__file__).resolve().parent.parent
    files = sorted((project / "study").glob("*.py"))
    files += [project / "study" / "requirements.txt"]
    files += sorted((project / "centroid+coreset" / "src" / "patchcore_candidate").glob("*.py"))
    return canonical_hash({
        path.relative_to(project).as_posix():
            hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
        for path in files
    })
