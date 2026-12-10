"""Execute the product's validator without the Agent's credentials or GPU state."""
import json
import sys
from ..core.errors import LiftError


def main():
    try:
        request = json.load(sys.stdin)
        if request['action'] == 'architecture':
            import torch

            if not torch.cuda.is_available():
                raise LiftError('environment_failure', 'CUDA GPU unavailable')
            major, minor = torch.cuda.get_device_capability()
            result = {'ok': True, 'arch': f'sm_{major}{minor}'}
        elif request['action'] == 'validate':
            from .runner import run

            result = run(request['contract'], request['dsl'], request['nvcc'], request['work'], request['dsl_backend'])
        else:
            raise LiftError('validation_failure', 'unknown runtime validator action')
    except LiftError as exc:
        result = exc.record()
    except Exception as exc:
        result = LiftError('validation_failure', f'{type(exc).__name__}: {exc}').record()
    print(json.dumps(result, allow_nan=False))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
