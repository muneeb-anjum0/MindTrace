import hashlib
import os
import struct
from pathlib import Path

from mindtrace.inference.discovery import discover_models, quantization_from_name


def _write_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _write_gguf(path: Path) -> None:
    metadata = [
        ("general.architecture", 8, _write_string("test-arch")),
        ("general.context_length", 4, struct.pack("<I", 2048)),
        ("tokenizer.chat_template", 8, _write_string("{{ prompt }}")),
    ]
    contents = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(metadata)))
    for key, value_type, value in metadata:
        contents.extend(_write_string(key))
        contents.extend(struct.pack("<I", value_type))
        contents.extend(value)
    path.write_bytes(contents)


def test_quantization_from_name() -> None:
    assert quantization_from_name(Path("model-Q4_K_M.gguf")) == "Q4_K_M"


def test_discovery_skips_missing_directory(tmp_path: Path) -> None:
    assert discover_models([tmp_path / "missing"], tmp_path / "cache") == []


def test_discovery_finds_programmatically_generated_gguf(tmp_path: Path) -> None:
    model_path = tmp_path / "sample-Q4_K_M.gguf"
    _write_gguf(model_path)

    models = discover_models([tmp_path], tmp_path / "cache")

    assert len(models) == 1
    assert models[0].architecture == "test-arch"
    assert models[0].context_length == 2048
    assert models[0].chat_template_available
    assert models[0].fingerprint == f"sha256:{hashlib.sha256(model_path.read_bytes()).hexdigest()}"


def test_fingerprint_cache_distinguishes_same_named_files(tmp_path: Path) -> None:
    first = tmp_path / "first" / "same.gguf"
    second = tmp_path / "second" / "same.gguf"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"GGUF-first")
    second.write_bytes(b"GGUF-other")
    shared_time = 1_700_000_000_000_000_000
    os.utime(first, ns=(shared_time, shared_time))
    os.utime(second, ns=(shared_time, shared_time))
    cache_dir = tmp_path / "cache"

    first_model = discover_models([first.parent], cache_dir)[0]
    second_model = discover_models([second.parent], cache_dir)[0]

    assert first_model.fingerprint != second_model.fingerprint
    assert len(list(cache_dir.glob("*.sha256.json"))) == 2


def test_fingerprint_cache_invalidates_when_file_changes(tmp_path: Path) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"initial")
    cache_dir = tmp_path / "cache"
    original = discover_models([tmp_path], cache_dir)[0].fingerprint

    model_path.write_bytes(b"modified content")
    updated = discover_models([tmp_path], cache_dir)[0].fingerprint

    assert original != updated
    assert updated == f"sha256:{hashlib.sha256(model_path.read_bytes()).hexdigest()}"


def test_discovery_rejects_symlink_escape_and_deduplicates_aliases(tmp_path: Path) -> None:
    model_root = tmp_path / "models"
    model_root.mkdir()
    inside = model_root / "inside.gguf"
    _write_gguf(inside)
    outside = tmp_path / "outside.gguf"
    _write_gguf(outside)
    (model_root / "inside-alias.gguf").symlink_to(inside)
    (model_root / "outside-alias.gguf").symlink_to(outside)
    (model_root / "broken.gguf").symlink_to(tmp_path / "missing.gguf")

    models = discover_models([model_root], tmp_path / "cache")

    assert len(models) == 1
    assert models[0].path == inside.resolve()
