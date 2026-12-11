from mindtrace.config.settings import Settings


def test_default_settings_do_not_assume_a_machine_model_directory(monkeypatch) -> None:
    monkeypatch.delenv("MINDTRACE_MODEL_DIRS", raising=False)

    settings = Settings(_env_file=None)

    assert settings.model_dirs == []
