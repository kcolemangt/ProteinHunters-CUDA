"""Exercise the release upload checks with small synthetic artifacts."""

import gzip
import hashlib
import io
import json
import tarfile
import zipfile

import pytest

from tools.check_release_artifacts import check


@pytest.fixture
def artifacts(tmp_path):
    commit = b"tree example\n\nSynthetic release fixture\n"
    bundle = b"synthetic native source"
    manifest = {
        "commit": hashlib.sha1(f"commit {len(commit)}\0".encode() + commit).hexdigest(),
        "bundled_source": {
            "archive": "vendor/source.tar.gz",
            "sha256": hashlib.sha256(bundle).hexdigest(),
            "commit_object": "vendor/source.commit",
        },
    }
    metadata = b"Name: proteinhunters-cuda\nVersion: 0.1.0a1\n"
    files = {
        "pyproject.toml": b'[project]\nname = "proteinhunters-cuda"\nversion = "0.1.0a1"\n',
        "PKG-INFO": metadata,
        "upstream.json": json.dumps(manifest).encode(),
        "vendor/source.tar.gz": bundle,
        "vendor/source.commit": commit,
        "src/proteinhunters/__init__.py": b'"""Synthetic package."""\n',
    }

    def build(*, source_changes=None, wheel_source=None):
        source = tmp_path / "proteinhunters_cuda-0.1.0a1.tar.gz"
        content = {**files, **(source_changes or {})}
        with tarfile.open(source, "w:gz") as archive:
            for name, data in content.items():
                member = tarfile.TarInfo("proteinhunters_cuda-0.1.0a1/" + name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        with zipfile.ZipFile(
            tmp_path / "proteinhunters_cuda-0.1.0a1-py3-none-any.whl", "w"
        ) as wheel:
            wheel.writestr("proteinhunters_cuda-0.1.0a1.dist-info/METADATA", metadata)
            wheel.writestr(
                "proteinhunters/__init__.py",
                wheel_source
                if wheel_source is not None
                else files["src/proteinhunters/__init__.py"],
            )
        return tmp_path

    return build


def test_fresh_matching_artifacts_report_their_checksums(artifacts):
    result = check(artifacts())
    assert result["name"] == "proteinhunters-cuda"
    assert len(result["artifacts"]) == 2
    assert all(len(row["sha256"]) == 64 for row in result["artifacts"])


def test_stale_distribution_cannot_enter_upload_selection(artifacts):
    output = artifacts()
    (output / "old.whl").write_bytes(b"old wheel")
    with pytest.raises(ValueError, match="exactly one fresh wheel"):
        check(output)


def test_wheel_cannot_silently_diverge_from_source(artifacts):
    with pytest.raises(ValueError, match="disagree"):
        check(artifacts(wheel_source=b"different source"))


def test_native_archive_corruption_prevents_publication(artifacts):
    with pytest.raises(ValueError, match="checksum"):
        check(artifacts(source_changes={"vendor/source.tar.gz": b"damaged"}))


def test_historical_host_path_requires_review(artifacts):
    private = "/" + "home" + "/" + "reviewer" + "/dataset"
    with pytest.raises(ValueError, match="absolute host paths"):
        check(
            artifacts(
                source_changes={
                    "docs/history.json": json.dumps({"path": private}).encode()
                }
            )
        )


def test_compressed_historical_record_without_host_paths_is_allowed(artifacts):
    record = gzip.compress(
        json.dumps({"seconds": 1.25, "path": "<experiment-root>/run"}).encode()
    )
    assert (
        check(artifacts(source_changes={"docs/history.json.gz": record}))["name"]
        == "proteinhunters-cuda"
    )


def test_compressed_historical_host_path_requires_review(artifacts):
    private = "/" + "home" + "/" + "reviewer" + "/dataset"
    record = gzip.compress(json.dumps({"path": private}).encode())
    with pytest.raises(ValueError, match="absolute host paths"):
        check(artifacts(source_changes={"docs/history.json.gz": record}))


def test_in_tree_native_source_is_validated_and_rejects_compiled_binaries(tmp_path):
    cpp_pin = {
        "repository": "https://github.com/sokrypton/colabfold-cpp",
        "commit": "a" * 40,
    }
    manifest = {
        "in_tree": True,
        "source_directory": "native/colabfold-cuda",
        "upstream": {"dependencies": {"cpp": cpp_pin}},
    }
    metadata = b"Name: proteinhunters-cuda\nVersion: 0.1.0a1\n"
    base_files = {
        "pyproject.toml": b'[project]\nname = "proteinhunters-cuda"\nversion = "0.1.0a1"\n',
        "PKG-INFO": metadata,
        "upstream.json": json.dumps(manifest).encode(),
        "src/proteinhunters/__init__.py": b'"""Synthetic package."""\n',
        "native/colabfold-cuda/build.sh": b"#!/bin/sh\n",
        "native/colabfold-cuda/LICENSE": b"license\n",
        "native/colabfold-cuda/grad/design_server.cu": b"int main(){}\n",
        "native/colabfold-cuda/grad/ef2_design_server.cu": b"int main(){}\n",
        "native/colabfold-cuda/cpp/featurise/standalone.cpp": b"int main(){}\n",
        "native/colabfold-cuda/cpp/UPSTREAM_SOURCE.json": json.dumps(cpp_pin).encode(),
    }

    def build(subdir, extra=None):
        out = tmp_path / subdir
        out.mkdir()
        content = {**base_files, **(extra or {})}
        with tarfile.open(out / "proteinhunters_cuda-0.1.0a1.tar.gz", "w:gz") as arc:
            for name, data in content.items():
                member = tarfile.TarInfo("proteinhunters_cuda-0.1.0a1/" + name)
                member.size = len(data)
                arc.addfile(member, io.BytesIO(data))
        with zipfile.ZipFile(
            out / "proteinhunters_cuda-0.1.0a1-py3-none-any.whl", "w"
        ) as whl:
            whl.writestr("proteinhunters_cuda-0.1.0a1.dist-info/METADATA", metadata)
            whl.writestr(
                "proteinhunters/__init__.py",
                base_files["src/proteinhunters/__init__.py"],
            )
        return out

    assert check(build("ok"))["name"] == "proteinhunters-cuda"
    assert check(build("ok_pub"), public=True)["name"] == "proteinhunters-cuda"
    assert (
        check(
            build(
                "dialect", {"src/proteinhunters/job.py": b'{"dialect": "alphafold3"}\n'}
            ),
            public=True,
        )["name"]
        == "proteinhunters-cuda"
    )
    with pytest.raises(ValueError, match="restricted model references"):
        check(
            build("leak_af3", {"docs/report.md": b"Validated with AlphaFold 3\n"}),
            public=True,
        )
    with pytest.raises(ValueError, match="restricted model references"):
        check(
            build("leak_px2", {"docs/report.md": b"Tested protenix2 weights\n"}),
            public=True,
        )
    with pytest.raises(ValueError, match="Unexpected compiled or runtime native asset"):
        check(build("bin", {"native/colabfold-cuda/cf-af3": b"ELF"}))
    with pytest.raises(ValueError, match="Unexpected local assets"):
        check(build("mpnn", {"native/LigandMPNN/run.py": b"print(1)\n"}))


def test_source_archive_with_setup_mpnn_requires_mpnn_source_json(artifacts):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    manifest_lines = (root / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert (root / "tools" / "mpnn-source.json").is_file()
    assert "include tools/mpnn-source.json" in manifest_lines
    with pytest.raises(ValueError, match=r"tools/mpnn-source\.json"):
        check(artifacts(source_changes={"tools/setup_mpnn.sh": b"#!/bin/sh\n"}))
    assert (
        check(
            artifacts(
                source_changes={
                    "tools/setup_mpnn.sh": b"#!/bin/sh\n",
                    "tools/mpnn-source.json": b"{}\n",
                }
            )
        )["name"]
        == "proteinhunters-cuda"
    )
