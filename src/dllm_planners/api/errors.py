"""Errors of the trace API. Each subclass carries the HTTP status the app returns for it."""


class ApiError(Exception):
    status_code: int = 500


class InvalidRequest(ApiError):
    """A malformed id or query. 400, so that 422 stays FastAPI's own validation shape."""

    status_code = 400


class NotFound(ApiError):
    status_code = 404


class Conflict(ApiError):
    status_code = 409


class UnknownModel(ApiError):
    """The trace needs a model that configs/models.yaml does not list: a state conflict."""

    status_code = 409


class TokenizerUnavailable(ApiError):
    status_code = 503


class CorruptRun(ApiError):
    status_code = 500
