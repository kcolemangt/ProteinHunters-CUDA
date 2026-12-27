"""Verify a freshly built wheel and source archive before selecting uploads."""

import argparse
import gzip
import hashlib
import json
import re
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

LOCAL_PATH = re.compile(r"/(?:home|Users)/[^/\s\"'<>]+|/(?:ssd|mnt)/[^/\s\"'<>]+")

PUBLIC_FORBIDDEN_TEXT = re.compile(
    r"\b(?:alphafold\s*-?\s*3|protenix\s*-?\s*2|helixfold\s*-?\s*3|"
    r"post_mpnn_af3|heldout-af3|af3-revalidation|WEIGHTS_TERMS_OF_USE)\b",
    re.IGNORECASE,
)

# Upstream colabfold-cuda's featurizer requires `"dialect": "alphafold3"` in
# JSON job specs for every open model (boltz2, openbind0, opendde, etc.).
ALLOWED_SCHEMA_DIALECT = re.compile(r'"dialect"\s*:\s*"alphafold3"')


IN_TREE_MARKERS = (
    "build.sh",
    "LICENSE",
    "grad/design_server.cu",
    "grad/ef2_design_server.cu",
    "cpp/featurise/standalone.cpp",
    "cpp/UPSTREAM_SOURCE.json",
)

FORBIDDEN_NATIVE_FILES = re.compile(
    r"^(?:cf-[^/]+|.*\.o|grad/(?:design_server|ef2_design_server|test_[^/.]+)|"
    r"cpp/featurise/(?:featurise|[^/]+-featurise|msa-search|fetch-weights|"
    r"resolve-templates|chem-probe)|mpnn/weights/.*|weights/.*|work/.*|ccd/.*)$"
)


OVERLAY_MARKERS = (
    "files/grad/design_server.cu",
    "files/grad/ef2_design_server.cu",
    "files/mpnn/src/mpnn.cu",
    "files/allatom/src/design_soft.cuh",
    "files/cpp/featurise/retained_input.h",
)


def check(directory, *, public=False):
    files = sorted(directory.iterdir())
    wheels = [path for path in files if path.suffix == ".whl"]
    sources = [path for path in files if path.name.endswith(".tar.gz")]
    if len(wheels) != 1 or len(sources) != 1:
        raise ValueError(
            "Select an output directory with exactly one fresh wheel and one source archive"
        )
    with tarfile.open(sources[0]) as source, zipfile.ZipFile(wheels[0]) as wheel:
        members = {member.name: member for member in source if member.isfile()}
        roots = {name.split("/", 1)[0] for name in members}
        if len(roots) != 1:
            raise ValueError("Source archive must contain one project directory")
        root = roots.pop() + "/"

        def read(path):
            return source.extractfile(members[root + path]).read()

        project = read("pyproject.toml").decode()
        project_section = project.split("[project]\n", 1)[1].split("\n[", 1)[0]
        expected = {}
        for key in ("name", "version"):
            expected[key] = re.search(
                rf'^{key}\s*=\s*"([^"]+)"', project_section, re.MULTILINE
            )[1]
        metadata_paths = [
            name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_paths) != 1:
            raise ValueError("Wheel must contain one metadata record")
        for metadata in (read("PKG-INFO"), wheel.read(metadata_paths[0])):
            parsed = BytesParser().parsebytes(metadata)
            if any(parsed[key] != expected[key] for key in ("name", "version")):
                raise ValueError("Archive metadata differs from pyproject.toml")
        normalized = expected["name"].replace("-", "_")
        if not all(
            path.name.startswith(normalized + "-" + expected["version"])
            for path in (sources[0], wheels[0])
        ):
            raise ValueError("Archive filenames differ from their project metadata")
        manifest = json.loads(read("upstream.json"))
        in_tree_prefix = None
        overlay_prefix = None
        if manifest.get("overlay"):
            overlay = manifest["overlay"]
            overlay_prefix = overlay["directory"].strip("/") + "/"
            if (
                hashlib.sha256(read(overlay["cuda_patch"])).hexdigest()
                != overlay["cuda_patch_sha256"]
            ):
                raise ValueError(
                    "Overlay cuda.patch checksum differs from upstream.json"
                )
            if (
                hashlib.sha256(read(overlay["cpp_patch"])).hexdigest()
                != overlay["cpp_patch_sha256"]
            ):
                raise ValueError(
                    "Overlay cpp.patch checksum differs from upstream.json"
                )
            missing = [
                overlay_prefix + rel
                for rel in OVERLAY_MARKERS
                if (root + overlay_prefix + rel) not in members
            ]
            if missing:
                raise ValueError(
                    "Native overlay is incomplete in source archive: "
                    + ", ".join(missing)
                )
        elif manifest.get("in_tree"):
            in_tree_prefix = manifest["source_directory"].strip("/") + "/"
            missing = [
                in_tree_prefix + rel
                for rel in IN_TREE_MARKERS
                if (root + in_tree_prefix + rel) not in members
            ]
            if missing:
                raise ValueError(
                    "In-tree native source is incomplete in source archive: "
                    + ", ".join(missing)
                )
            cpp_pin = manifest.get("upstream", {}).get("dependencies", {}).get("cpp")
            if cpp_pin:
                cpp_meta = json.loads(read(in_tree_prefix + "cpp/UPSTREAM_SOURCE.json"))
                if cpp_meta.get("repository") != cpp_pin.get(
                    "repository"
                ) or cpp_meta.get("commit") != cpp_pin.get("commit"):
                    raise ValueError(
                        "In-tree native cpp/UPSTREAM_SOURCE.json differs from upstream.json"
                    )
        else:
            bundle = manifest["bundled_source"]
            if hashlib.sha256(read(bundle["archive"])).hexdigest() != bundle["sha256"]:
                raise ValueError("Native archive checksum differs from upstream.json")
            commit = read(bundle["commit_object"])
            if (
                hashlib.sha1(f"commit {len(commit)}\0".encode() + commit).hexdigest()
                != manifest["commit"]
            ):
                raise ValueError("Native commit object differs from upstream.json")
        if (root + "tools/setup_mpnn.sh") in members and (
            root + "tools/mpnn-source.json"
        ) not in members:
            raise ValueError(
                "Source archive contains tools/setup_mpnn.sh without tools/mpnn-source.json"
            )
        for name in wheel.namelist():
            if (
                name.startswith("proteinhunters/")
                and name.endswith(".py")
                and wheel.read(name) != read("src/" + name)
            ):
                raise ValueError("Wheel and source archive disagree on " + name)
        findings = []
        public_findings = []
        for name in members:
            relative = name[len(root) :]
            if relative.startswith(("weights/", "dist/", ".venv/")):
                raise ValueError(
                    "Unexpected local assets in source archive: " + relative
                )
            if relative.startswith("native/"):
                if not in_tree_prefix or not relative.startswith(in_tree_prefix):
                    raise ValueError(
                        "Unexpected local assets in source archive: " + relative
                    )
                native_rel = relative[len(in_tree_prefix) :]
                if FORBIDDEN_NATIVE_FILES.match(native_rel):
                    raise ValueError(
                        "Unexpected compiled or runtime native asset in source archive: "
                        + relative
                    )
            if in_tree_prefix and relative.startswith(
                (in_tree_prefix + "bench/", in_tree_prefix + "dev/")
            ):
                continue
            if relative.endswith(
                (
                    ".py",
                    ".json",
                    ".json.gz",
                    ".md",
                    ".sh",
                    ".toml",
                    ".yml",
                    ".csv",
                    ".svg",
                    ".txt",
                )
            ):
                data = read(relative)
                if relative.endswith(".json.gz"):
                    data = gzip.decompress(data)
                text = data.decode("utf-8", errors="replace")
                if relative.endswith(
                    (".py", ".json", ".json.gz", ".md", ".sh", ".toml", ".yml")
                ) and LOCAL_PATH.search(text):
                    findings.append(relative)
                if public and not (
                    (in_tree_prefix and relative.startswith(in_tree_prefix))
                    or (overlay_prefix and relative.startswith(overlay_prefix))
                    or relative
                    in (
                        "licenses/colabfold-cuda.txt",
                        "tools/check_release_artifacts.py",
                        "tests/test_release_artifacts.py",
                    )
                ):
                    scrubbed = ALLOWED_SCHEMA_DIALECT.sub("", text)
                    if PUBLIC_FORBIDDEN_TEXT.search(scrubbed):
                        public_findings.append(relative)
        if findings:
            raise ValueError("Review absolute host paths in " + ", ".join(findings))
        if public_findings:
            raise ValueError(
                "Public release contains restricted model references in "
                + ", ".join(sorted(public_findings))
            )
    return {
        "name": expected["name"],
        "version": expected["version"],
        "artifacts": [
            {
                "filename": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in (wheels[0], sources[0])
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--public",
        action="store_true",
        help="Also enforce zero AF3/Protenix-2 references outside native/colabfold-cuda/",
    )
    args = parser.parse_args()
    print(json.dumps(check(args.directory, public=args.public), indent=2))


if __name__ == "__main__":
    main()
