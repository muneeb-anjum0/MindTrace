from pathlib import Path

from mindtrace.inference.discovery import discover_models, quantization_from_name


def test_quantization_from_name() -> None:
    assert quantization_from_name(Path("model-Q4_K_M.gguf")) == "Q4_K_M"


def test_discovery_skips_missing_directory(tmp_path: Path) -> None:
    assert discover_models([tmp_path / "missing"], tmp_path / "cache") == []


def test_discovery_finds_real_model(tmp_path: Path) -> None:
    models = discover_models([Path("/home/muneebanjum/Model")], tmp_path)
    assert models
    assert all(model.fingerprint.startswith("sha256:") for model in models)
    assert all(model.file_size > 0 for model in models)
