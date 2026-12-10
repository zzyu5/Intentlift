"""Run extension code without write access to host repositories or network."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .errors import LiftError
from .extension_tree import extension_lock, fingerprint


PACKAGE = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PACKAGE.parent
ROOT = SOURCE_ROOT.parent if (SOURCE_ROOT.parent / 'pyproject.toml').is_file() else PACKAGE
EXTENSIONS = PACKAGE / 'extensions'
KNOWLEDGE = PACKAGE / 'knowledge'
VALIDATION = PACKAGE / 'validation'
REFERENCE_PROJECTS = tuple(Path.home() / name for name in ('Intent', 'compilerinfra', 'CompilerInfra-lift', 'lift-bench'))
CODE_ROOTS = (ROOT, Path.home() / 'Intentlift', *REFERENCE_PROJECTS)


def run_worker(request, inputs):
    if not shutil.which("bwrap"):
        raise LiftError("infrastructure_failure", "bubblewrap required; no unsafe fallback")
    command = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev",
               "--proc", "/proc", "--tmpfs", str(Path('/tmp').resolve()),
               "--unshare-net", "--unshare-pid", "--cap-drop", "ALL",
               "--die-with-parent", "--new-session", "--clearenv"]
    # Host temporary inputs would otherwise be hidden by the private /tmp.
    temporary_root = Path('/tmp').resolve()
    for name in dict.fromkeys([sys.prefix, SOURCE_ROOT, *inputs]):
        path = Path(name).resolve(strict=True)
        if path != temporary_root and path.is_relative_to(temporary_root):
            command += ['--ro-bind', str(path), str(path)]
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp",
           "PYTHONPATH": str(SOURCE_ROOT), "PYTHONDONTWRITEBYTECODE": "1",
           "TMPDIR": "/tmp", "LANG": "C.UTF-8"}
    for name, value in env.items():
        command += ["--setenv", name, value]
    command += [sys.executable, "-m", "intentlift.core.worker"]
    completed = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True)
    if completed.returncode:
        raise LiftError("infrastructure_failure", "compiler sandbox failed", diagnostic=completed.stderr[-2000:])
    try:
        return json.loads(completed.stdout)
    except ValueError as exc:
        raise LiftError("extension_invalid", "compiler worker did not return valid JSON") from exc


def compiler_worker(request, *, diagnose_source=False):
    extension_root = Path(request['extension_root']).resolve(strict=True)
    destination = {'extension_root': str(extension_root)}
    with extension_lock(extension_root):
        compiled_from = fingerprint(extension_root)
        if request.get('action') == 'inspect':
            result = run_worker({'action': 'inspect', **destination}, [extension_root])
        else:
            frontend = {key: request[key] for key in ('source', 'source_sha256', 'entry', 'clang',
                        'cuda_path', 'arch', 'include_dirs', 'grid', 'block', 'shared_mem', 'parameters')}
            frontend['force_includes'] = request.get('force_includes', [])
            inputs = [extension_root, frontend['source'], frontend['clang'],
                      *frontend['include_dirs'], *frontend['force_includes']]
            if 'nvcc' in request:
                nvcc = shutil.which(request['nvcc'])
                frontend['nvcc'] = str(Path(nvcc).resolve()) if nvcc else request['nvcc']
                if nvcc:
                    inputs.append(nvcc)
            if request.get('action') == 'cuda_dependencies':
                return run_worker({'action': 'cuda_dependencies', 'input': frontend}, inputs)
            parsed = run_worker({'action': 'parse', 'input': frontend, **destination}, inputs)
            if request.get('action') == 'source_ast':
                return parsed
            result = (run_worker({'parsed': parsed['parsed'], **destination}, [extension_root])
                      if parsed.get('ok') else parsed)
            if diagnose_source and parsed.get('ok') and result.get('kind') in {'capability_missing', 'extension_invalid'}:
                from ..agents.source_ast import describe_structure

                result.setdefault('details', {})['input_structure'] = describe_structure(parsed['parsed'])
    return {**result, 'compiler_sha256': compiled_from}
