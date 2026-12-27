"""Target MSA search with an integrity-checked, process-safe shared cache.

Each protein chain is searched independently. Paired alignments between distinct
design targets would invent a biological pairing, so this adapter never requests
them. Automatic mode preserves existing inline alignments and searches for
missing protein target alignments through the configured provider.
"""

import argparse
import contextlib
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_SERVER = "https://api.colabfold.com"
DEFAULT_CACHE = Path.home() / ".cache" / "proteinhunters" / "msa"
LETTERS = frozenset("ACDEFGHIKLMNPQRSTVWYX")


def env_truthy(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def normalize_sequence(sequence):
    sequence = "".join(sequence.split()).upper()
    if not sequence or set(sequence) - LETTERS:
        raise ValueError("MSA search requires a nonempty protein sequence")
    return sequence


def validate_a3m(text, sequence):
    """Validate query identity and aligned lengths, allowing A3M insertions."""
    sequence = normalize_sequence(sequence)
    records, current = [], None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if current is not None:
                records.append("".join(current))
            current = []
        else:
            if current is None:
                raise ValueError("A3M sequence appears before its header")
            if any(not (c.isascii() and (c.isalpha() or c in "-.")) for c in line):
                raise ValueError("Invalid A3M sequence character")
            current.append(line)
    if current is not None:
        records.append("".join(current))
    aligned = [
        "".join(c for c in row if not c.islower() and c != ".") for row in records
    ]
    if not aligned or aligned[0] != sequence:
        raise ValueError("A3M query does not match the requested protein sequence")
    if any(len(row) != len(sequence) or set(row) - LETTERS - {"-"} for row in aligned):
        raise ValueError("A3M rows must match the query alignment length")
    return len(aligned)


@contextlib.contextmanager
def cache_lock(path, timeout):
    # flock is available on the Linux native runtime and on the macOS CPU CI.
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Timed out waiting for the shared MSA cache"
                    ) from None
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class MSASearch:
    def __init__(
        self,
        binary,
        *,
        cache=DEFAULT_CACHE,
        server=DEFAULT_SERVER,
        database_id="colabfold-current",
        timeout=1200,
        refresh=False,
        allow_remote=True,
    ):
        parsed = urlsplit(server)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "MSA server must be an HTTP(S) base URL without credentials or query parameters"
            )
        if not database_id.strip() or not 0 < timeout < float("inf"):
            raise ValueError(
                "MSA database identity and a finite positive timeout are required"
            )
        # The native featurizer dispatches on argv[0]; resolving its msa-search
        # symlink would silently select the generic featurise entrypoint.
        self.binary = None if binary is None else Path(binary).expanduser().absolute()
        self.cache = None if cache is None else Path(cache).expanduser().resolve()
        self.server = server.rstrip("/")
        self.database_id = database_id
        self.timeout, self.refresh = timeout, refresh
        self.allow_remote = bool(allow_remote)

    def identity(self, sequence):
        return {
            "schema_version": 1,
            "method": "native-colabfold-unpaired-v1",
            "sequence": normalize_sequence(sequence),
            "server": self.server,
            "database_id": self.database_id,
        }

    def fetch(self, sequence, output):
        sequence = normalize_sequence(sequence)
        output = Path(output)
        identity = self.identity(sequence)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = None if self.cache is None else self.cache / key[:2] / (key + ".json")
        lock = (
            contextlib.nullcontext()
            if path is None
            else cache_lock(path.with_suffix(".lock"), self.timeout + 30)
        )
        with lock:
            invalid = False
            if path is not None and path.exists() and not self.refresh:
                try:
                    entry = json.loads(path.read_text())
                    if (
                        not isinstance(entry, dict)
                        or not isinstance(entry.get("a3m"), str)
                        or entry.get("identity") != identity
                        or hashlib.sha256(entry["a3m"].encode()).hexdigest()
                        != entry.get("sha256")
                    ):
                        raise ValueError("MSA cache identity or checksum mismatch")
                    rows = validate_a3m(entry["a3m"], sequence)
                except (OSError, ValueError, KeyError, TypeError):
                    invalid = True
                else:
                    return entry["a3m"], {
                        "cache_key": key,
                        "cache_hit": True,
                        "rows": rows,
                        "sha256": entry["sha256"],
                        "server": self.server,
                        "database_id": self.database_id,
                    }
            if not self.allow_remote:
                if self.refresh:
                    reason = "refresh was requested"
                elif invalid:
                    reason = "cached entry is invalid"
                elif path is None:
                    reason = "MSA cache is disabled"
                else:
                    reason = "no cached alignment was found"
                raise RuntimeError(
                    f"Offline/cache-only MSA mode blocked remote search ({reason}; "
                    f"cache_key={key[:12]}). Populate the MSA cache "
                    "(or pass --msa-mode single to proteinhunters-generate)."
                )
            text, search = self._search(sequence, output)
            rows = validate_a3m(text, sequence)
            digest = hashlib.sha256(text.encode()).hexdigest()
            if path is not None:
                entry = {"identity": identity, "a3m": text, "sha256": digest}
                # Same-directory replace makes readers see either complete entry.
                with tempfile.NamedTemporaryFile(
                    mode="w", dir=path.parent, suffix=".tmp", delete=False
                ) as stream:
                    temporary = Path(stream.name)
                    try:
                        json.dump(entry, stream)
                        stream.flush()
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
            return text, {
                "cache_key": key,
                "cache_hit": False,
                "cache_replaced_invalid": invalid,
                "rows": rows,
                "sha256": digest,
                "server": self.server,
                "database_id": self.database_id,
                **search,
            }

    def _search(self, sequence, output):
        if not self.allow_remote:
            raise RuntimeError(
                "Offline/cache-only MSA mode blocked remote search. "
                "Populate the MSA cache "
                "(or pass --msa-mode single to proteinhunters-generate)."
            )
        if (
            self.binary is None
            or not self.binary.is_file()
            or not os.access(self.binary, os.X_OK)
        ):
            raise FileNotFoundError(
                "Build the native msa-search executable or provide --msa-search-binary"
            )
        output.mkdir(parents=True, exist_ok=False)
        result = output / "search.json"
        command = [
            str(self.binary),
            str(result),
            "--sequence=" + sequence,
            "--msa-server=" + self.server,
        ]
        started = time.perf_counter()
        log_path = output / "search.log"
        with log_path.open("x") as log:
            print(
                f"[msa] Requesting remote MSA search ({len(sequence)} aa) from "
                f"{self.server} (use --offline / PROTEINHUNTERS_OFFLINE=1, or "
                "--msa-mode single/cache-only in proteinhunters-generate, "
                "to prevent remote uploads).",
                file=sys.stderr,
                flush=True,
            )
            try:
                subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=self.timeout,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    f"Remote MSA search failed with exit code {exc.returncode} "
                    f"(server={self.server}, log={log_path})"
                ) from None
            except subprocess.TimeoutExpired:
                raise RuntimeError(
                    f"Remote MSA search timed out after {self.timeout}s "
                    f"(server={self.server}, log={log_path})"
                ) from None
        job = json.loads(result.read_text())
        proteins = [e["protein"] for e in job.get("sequences", []) if "protein" in e]
        if (
            len(proteins) != 1
            or normalize_sequence(proteins[0]["sequence"]) != sequence
        ):
            raise ValueError("MSA search returned a different query")
        return proteins[0]["unpairedMsa"], {
            "search_seconds": time.perf_counter() - started,
            "command": command,
        }


def target_msas(job, search, output, *, force_search=False):
    """Copy target alignments into a job; never search a changing binder sequence."""
    from proteinhunters.job_spec import binder_strands

    document = copy.deepcopy(job)
    records = []
    for entity in document["sequences"][len(binder_strands(document)) :]:
        protein = entity.get("protein")
        if protein is None:
            continue
        sequence = normalize_sequence(protein["sequence"])
        if protein.get("unpairedMsa") and not force_search:
            records.append(
                {
                    "chain": protein["id"],
                    "source": "provided",
                    "rows": validate_a3m(protein["unpairedMsa"], sequence),
                }
            )
            continue
        if protein.get("unpairedMsaPath"):
            if force_search:
                raise ValueError(
                    "Forced MSA search requires inline alignments; resolve unpairedMsaPath first"
                )
            records.append(
                {
                    "chain": protein["id"],
                    "source": "provided",
                    "path": protein["unpairedMsaPath"],
                }
            )
            continue
        text, record = search.fetch(
            sequence, Path(output) / ("chain-" + str(protein["id"]))
        )
        protein["unpairedMsa"] = text
        records.append({"chain": protein["id"], "source": "search", **record})
    return document, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--database-id", default="colabfold-current")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--cache-only",
        "--offline",
        dest="cache_only",
        action="store_true",
        default=env_truthy("PROTEINHUNTERS_OFFLINE"),
        help="fail closed on cache miss instead of querying the remote MSA server "
        "(also enabled by PROTEINHUNTERS_OFFLINE=1)",
    )
    args = parser.parse_args(argv)
    if args.cache_only and args.refresh:
        parser.error(
            "--cache-only/--offline (or PROTEINHUNTERS_OFFLINE=1) cannot be combined with --refresh"
        )
    text, record = MSASearch(
        args.binary,
        cache=args.cache,
        server=args.server,
        database_id=args.database_id,
        refresh=args.refresh,
        allow_remote=not args.cache_only,
    ).fetch(args.sequence, args.output)
    print(json.dumps({"a3m": text, "provenance": record}, indent=2))


if __name__ == "__main__":
    main()
