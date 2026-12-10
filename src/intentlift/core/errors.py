DIAGNOSTIC_METADATA = ('stage', 'diagnostic_code')


def failure_diagnostic(result):
    """Project a failure without copying run artifacts or comparison output."""
    fields = ('kind', 'message', *DIAGNOSTIC_METADATA, 'details')
    return {key: result[key] for key in fields if key in result}


class LiftError(Exception):
    def __init__(self, kind, message, **details):
        super().__init__(message)
        self.kind = kind
        self.details = details

    def record(self):
        details = dict(self.details)
        metadata = {key: details.pop(key) for key in DIAGNOSTIC_METADATA if key in details}
        return {'ok': False, 'kind': self.kind, 'message': str(self), **metadata, 'details': details}

    @classmethod
    def from_record(cls, result, *, default_kind='infrastructure_failure',
                    default_message='execution infrastructure unavailable'):
        error = cls(result.get('kind', default_kind), result.get('message', default_message))
        error.details = {**result.get('details', {}),
                         **{key: result[key] for key in DIAGNOSTIC_METADATA if key in result}}
        return error


def require(condition, message, kind="capability_missing", **details):
    if not condition:
        raise LiftError(kind, message, **details)
