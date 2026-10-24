from dubber.openai_service import classify_openai_exception


class FakeError(Exception):
    def __init__(self, message: str, status_code=None, code=""):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def test_openai_error_categories() -> None:
    assert classify_openai_exception(FakeError("bad key", 401)).kind == "configuration"
    assert classify_openai_exception(
        FakeError("insufficient quota", 429, "insufficient_quota")
    ).kind == "credits"
    assert classify_openai_exception(FakeError("rate limit", 429)).kind == "rate_limit"


def test_network_error_is_retryable() -> None:
    class APIConnectionError(Exception):
        pass

    classified = classify_openai_exception(APIConnectionError("network connection failed"))
    assert classified.kind == "network"
    assert classified.retryable is True
