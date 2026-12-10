from ..core.errors import LiftError


def require(condition, message, kind="validation_failure", **details):
    if not condition:
        raise LiftError(kind, message, **details)
