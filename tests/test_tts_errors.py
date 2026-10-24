from dubber.tts_provider import GenerationCancelled, TTSProviderError


def test_local_tts_error_keeps_kind_and_retryability() -> None:
    exc = TTSProviderError(
        "XTTS worker se nepodařilo spustit.",
        kind="configuration",
        retryable=False,
    )
    assert exc.kind == "configuration"
    assert exc.retryable is False
    assert "XTTS worker" in str(exc)


def test_retryable_local_runtime_error() -> None:
    exc = TTSProviderError(
        "Dočasná chyba lokálního workeru.",
        kind="runtime",
        retryable=True,
    )
    assert exc.kind == "runtime"
    assert exc.retryable is True


def test_generation_cancelled_is_distinct_error() -> None:
    exc = GenerationCancelled()
    assert isinstance(exc, Exception)
