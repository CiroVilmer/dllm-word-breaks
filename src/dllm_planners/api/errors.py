"""Errors of the trace API. Each subclass carries the HTTP status the app returns for it."""


class ApiError(Exception):
    status_code: int = 500


class InvalidRequest(ApiError):
    status_code = 422


class NotFound(ApiError):
    status_code = 404


class Conflict(ApiError):
    status_code = 409


class UnknownModel(ApiError):
    status_code = 422


class TokenizerUnavailable(ApiError):
    status_code = 503


class CorruptRun(ApiError):
    status_code = 500
