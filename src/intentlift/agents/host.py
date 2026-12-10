"""Shared compiler Agent host. Every backend uses the same guarded tools."""
import ast
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import threading
from ..core.errors import LiftError, failure_diagnostic, require
from ..core.extension_tree import fingerprint, publish_extensions, snapshot_extensions
from ..core.frontend_compat import RULES_FILE, parse_overloads
from ..core.frontend_rules import AST_RULES_FILE, parse_ast_rules
from ..core.sandbox import ROOT, PACKAGE, EXTENSIONS, KNOWLEDGE, VALIDATION, REFERENCE_PROJECTS, compiler_worker
from .candidate_policy import IdentityDispatch
from .cuda_headers import CudaHeaders


STOP_KINDS = {'no_progress', 'boundary_required', 'dsl_expression_obstacle'}
REPAIR_KINDS = {'capability_missing', 'extension_invalid', 'generated_program_invalid', 'result_mismatch'}
FRONTEND_RULES = {RULES_FILE: parse_overloads, AST_RULES_FILE: parse_ast_rules}


def semantic_state(root):
    """Ignore comments, layout and docstrings for no-progress detection."""
    digest = hashlib.sha256()
    for path in sorted(Path(root).glob('*')):
        if not path.is_file() or path.suffix not in {'.py', '.json'}:
            continue
        digest.update(path.name.encode())
        try:
            if path.suffix == '.py':
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                            node.body = node.body[1:]
                content = ast.dump(tree, include_attributes=False)
            else:
                content = json.dumps(json.loads(path.read_text()), sort_keys=True)
        except (SyntaxError, ValueError):
            content = path.read_text()
        digest.update(content.encode())
    return digest.hexdigest()


def function(name, description, properties=None, required=None):
    return {'type': 'function', 'name': name, 'description': description, 'strict': True,
            'parameters': {'type': 'object', 'properties': properties or {},
                           'required': required or [], 'additionalProperties': False}}


TEXT = {'type': 'string'}
OFFSET = {'type': 'integer', 'minimum': 0, 'maximum': 2147483647}
TOOLS = [
    function('task_context', 'Read the actual CUDA input, current failure, observations and rules file path.'),
    function('inspect', 'Query candidate component registrations and normal pipeline.'),
    function('cuda_ast', 'Read resolved AST nodes for the current CUDA input. Definition 0 is the entry. Definition -1 lists reachable functions, record types and constants.',
             {'definition': {'type': 'integer', 'minimum': -1},
              'offset': OFFSET},
             ['definition', 'offset']),
    function('list_cuda_headers', 'List headers actually included by this CUDA input. Use an empty query for all paths, or filter by a path substring. Use offset 0 for the first page.',
             {'query': TEXT, 'offset': OFFSET}, ['query', 'offset']),
    function('read_cuda_header', 'Read an indexed CUDA dependency by line windows. With a query, return matching lines and their numbers. Without a query, offset is the first line minus one.',
             {'index': OFFSET, 'query': TEXT, 'offset': OFFSET}, ['index', 'query', 'offset']),
    function('read_file', 'Read compiler/knowledge by repository-relative path, component filename or approved absolute path.', {'path': TEXT}, ['path']),
    function('propose_changes', 'Submit complete candidate extension files for automatic recompilation and runtime validation. Explain functional generality and preservation.',
             {'files': {'type': 'array', 'items': {'type': 'object',
                        'properties': {'path': TEXT, 'content': TEXT}, 'required': ['path', 'content'], 'additionalProperties': False}},
              'functional_basis': TEXT, 'preservation_analysis': TEXT}, ['files', 'functional_basis', 'preservation_analysis']),
    function('edit_extensions', 'Replace uniquely matching source text in existing candidate extension files. The edit group is checked, compiled and validated just like complete file proposals.',
             {'edits': {'type': 'array', 'items': {'type': 'object', 'properties': {
                         'path': TEXT, 'old_text': TEXT, 'new_text': TEXT},
                         'required': ['path', 'old_text', 'new_text'], 'additionalProperties': False}},
              'functional_basis': TEXT, 'preservation_analysis': TEXT}, ['edits', 'functional_basis', 'preservation_analysis']),
    function('compile', 'Run the normal compiler on the candidate extensions. Large DSL outputs are accessible through read_generated.'),
    function('read_generated', 'Read a bounded line and column window from DSL produced during this session.',
             {'attempt': {'type': 'integer', 'minimum': 1},
              'line': {'type': 'integer', 'minimum': 1, 'maximum': 2147483647},
              'column': {'type': 'integer', 'minimum': 1, 'maximum': 2147483647}},
             ['attempt', 'line', 'column']),
    function('validate', 'Recompile current candidate and run the protected runtime validator on the exact generated DSL.'),
    function('stop', 'Report evidence for no progress, forbidden boundary, or proven DSL expression obstacle.',
             {'kind': {'type': 'string', 'enum': sorted(STOP_KINDS)}, 'evidence': TEXT,
              'next_requirement': TEXT}, ['kind', 'evidence', 'next_requirement']),
]


class AgentHost:
    def __init__(self, request, validator, work, model=None, backend="api", extension_root=None):
        self.request = request
        self.validator = validator
        self.work = Path(work).resolve()
        self.model = model
        self.backend = backend
        self._tool_lock = threading.RLock()
        self.extensions = Path(extension_root or EXTENSIONS).resolve(strict=True)
        protected = (PACKAGE / 'core', PACKAGE / 'agents', KNOWLEDGE, VALIDATION)
        require(not any(self.extensions.is_relative_to(path) or path.is_relative_to(self.extensions)
                        for path in (*protected, *REFERENCE_PROJECTS)),
                "invalid extension maintenance root", "boundary_required")
        self.needs_repair = True
        self.failure = {}
        self.last_failure = None
        self.source_diagnosed = False
        self.source_ast = None
        self.source_ast_rules = None
        self.cuda_headers = CudaHeaders(request)
        self.tool_calls = 0
        self.seen_idle = set()
        self.failed_states = set()
        self.warned_states = set()
        self.reviewed_stop = None
        self.candidate = self.work / 'candidate'
        self.original = snapshot_extensions(self.extensions, self.candidate)
        self.protected = {path: fingerprint(path) for path in protected}
        self.attempt = 0
        self.accepted = None
        self.stopped = None
        self.changes = []
        self.observations = []

    def compile(self):
        self.attempt += 1
        has_structure = self.source_diagnosed or 'input_structure' in self.failure.get('details', {})
        result = compiler_worker({**self.request, 'extension_root': str(self.candidate)},
                                 diagnose_source=not has_structure)
        self.source_diagnosed = has_structure or 'input_structure' in result.get('details', {})
        record = {k: v for k, v in result.items() if k != 'dsl'}
        record.update({'action': 'compile', 'attempt': self.attempt})
        self.observations.append(record)
        if result.get('ok'):
            path = self.work / f'generated_{self.attempt}.intent.py'
            path.write_text(result['dsl'])
            result['dsl_path'] = str(path)
        return result

    def read_source_ast(self, definition, offset):
        from .source_ast import describe_ast

        paths = [self.candidate / name for name in FRONTEND_RULES]
        rules = tuple(path.read_bytes() if path.exists() else None for path in paths)
        if self.source_ast is None or rules != self.source_ast_rules:
            result = compiler_worker({**self.request, 'action': 'source_ast',
                                      'extension_root': str(self.candidate)})
            if not result['ok']:
                return result
            self.source_ast = result['parsed']
            self.source_ast_rules = rules
        return describe_ast(self.source_ast, definition, offset)

    def read_generated(self, attempt, line, column):
        path = self.work / f'generated_{attempt}.intent.py'
        if attempt > self.attempt or not path.is_file():
            return LiftError('extension_invalid', 'no generated DSL for this compilation attempt',
                             attempt=attempt).record()
        with path.open() as source:
            window = [
                {'line': n, 'text': content.rstrip('\n')[column - 1:column + 599]}
                for n, content in enumerate(islice(source, line - 1, line + 10), line)
            ]
        return {'ok': True, 'attempt': attempt, 'column': column, 'lines': window}

    def validate(self):
        self.check_protected()
        result = self.compile()
        if not result.get('ok'):
            return {**result, 'attempt': self.attempt}
        dsl_path = result['dsl_path']
        validated = result['compiler_sha256']
        result = self.validator.validate(dsl_path, self.work / f'validation_{self.attempt}', generated=True)
        if not result.get('ok') and result.get('kind') in REPAIR_KINDS:
            self.needs_repair = True
        self.check_protected()
        self.observations.append({'action': 'validate', 'compiler_sha256': validated, 'attempt': self.attempt,
                                  'ok': result['ok'], **failure_diagnostic(result)})
        if result.get('ok'):
            require(self.changes or not self.needs_repair, 'Agent must explain a general compiler change before acceptance', 'boundary_required')
            published = publish_extensions(self.extensions, self.candidate, self.original, validated)
            self.accepted = {**result, 'compiler_sha256': published,
                             'dsl_path': dsl_path,
                             'accepted_components': sorted({f for change in self.changes for f in change['files']})}
        return {**result, 'attempt': self.attempt}

    def check_protected(self):
        for path, digest in self.protected.items():
            require(fingerprint(path) == digest, 'protected framework, knowledge or runtime validation changed during iteration',
                    'boundary_required')

    def read_file(self, path):
        requested = Path(path).expanduser()
        if requested.is_absolute():
            target = requested.resolve()
            if target == Path(self.request['source']).resolve():
                return {'ok': True, 'content': target.read_text()}
            for extension in (self.candidate, self.extensions, EXTENSIONS):
                if target.is_relative_to(extension):
                    target = (self.candidate / target.relative_to(extension)).resolve()
                    root = self.candidate
                    break
            else:
                if target.is_relative_to(PACKAGE):
                    root = PACKAGE
                elif target in (ROOT / 'README.md', ROOT / 'AGENTS.md'):
                    root = ROOT
                else:
                    raise LiftError('boundary_required', 'read path outside the compiler, knowledge and selected source', requested_path=path)
        else:
            parts = requested.parts
            if parts[:3] == ('src', 'intentlift', 'extensions'):
                root, suffix = self.candidate, Path(*parts[3:])
            elif parts[:1] == ('extensions',):
                root, suffix = self.candidate, Path(*parts[1:])
            elif len(parts) == 1 and (requested.suffix in {'.py', '.json'}
                                      or (self.candidate / requested).is_file()):
                root, suffix = self.candidate, requested
            elif parts[:2] == ('src', 'intentlift'):
                root, suffix = PACKAGE, Path(*parts[2:])
            elif parts[:1] in {('core',), ('agents',), ('validation',)}:
                root, suffix = PACKAGE, requested
            elif parts[:1] == ('knowledge',):
                root, suffix = KNOWLEDGE, Path(*parts[1:])
            elif str(requested) in {'README.md', 'AGENTS.md'}:
                root, suffix = ROOT, requested
            else:
                raise LiftError('boundary_required', 'read access limited to compiler and knowledge', requested_path=path)
            target = (root / suffix).resolve()
        require(target.is_relative_to(root) and target.suffix in {'.py', '.json', '.md'},
                'invalid read path', 'boundary_required', requested_path=path)
        if not target.is_file():
            components = sorted(p.name for p in self.candidate.iterdir() if p.is_file())
            return LiftError('extension_invalid', 'Compiler file not found; component filenames may be read directly.',
                             diagnostic_code='compiler_file_not_found', requested_path=path,
                             available_components=components).record()
        return {'ok': True, 'content': target.read_text()}

    def editable_extension(self, name):
        relative = Path(name)
        require(len(relative.parts) == 1 and relative.name not in {'__init__.py', '.', '..'}
                and (relative.suffix == '.py' or relative.name == 'pipeline.json' or relative.name in FRONTEND_RULES),
                'only direct extension Python files and supported extension declarations are writable',
                'boundary_required')
        path = self.candidate / relative
        require(not path.is_symlink(), 'extension symlink forbidden', 'boundary_required')
        return path

    def propose_changes(self, files, functional_basis, preservation_analysis):
        require(self.needs_repair, "normal compilation needs no Agent modification", "boundary_required")
        require(functional_basis.strip() and preservation_analysis.strip(), 'generality and preservation explanations required', 'boundary_required')
        require(files, 'empty changes do not add a capability', 'boundary_required')
        staged = {}
        for item in files:
            path = self.editable_extension(item['path'])
            content = item['content']
            require(len(content) <= 200_000, 'component too large', 'boundary_required')
            if path.suffix == '.py':
                IdentityDispatch(path.name).visit(ast.parse(content))
            elif path.name in FRONTEND_RULES:
                FRONTEND_RULES[path.name](content)
            else:
                data = json.loads(content)
                require(isinstance(data, list) and data and all(isinstance(x, str) for x in data),
                        'invalid pipeline list', 'extension_invalid')
            staged[path.name] = content
        before = fingerprint(self.candidate)
        for name, content in staged.items():
            (self.candidate / name).write_text(content)
        after = fingerprint(self.candidate)
        self.changes.append({'files': list(staged), 'functional_basis': functional_basis,
                             'preservation_analysis': preservation_analysis,
                             'changed': before != after})
        return {'ok': True, 'changed': before != after, 'compiler_sha256': after}

    def edit_extensions(self, edits, functional_basis, preservation_analysis):
        staged = {}
        for edit in edits:
            path = self.editable_extension(edit['path'])
            require(path.is_file(), 'edit requires an existing candidate file', 'extension_invalid', file=path.name)
            content = staged[path.name] if path.name in staged else path.read_text()
            old = edit['old_text']
            require(old and content.count(old) == 1, 'edit text must identify one occurrence',
                    'extension_invalid', file=path.name)
            staged[path.name] = content.replace(old, edit['new_text'], 1)
        return self.propose_changes([{'path': name, 'content': content} for name, content in staged.items()],
                                    functional_basis, preservation_analysis)

    def dispatch(self, name, args):
        if name == 'task_context':
            return {'ok': True, **self.context()}
        if name == 'inspect':
            return compiler_worker({'action': 'inspect', 'extension_root': str(self.candidate)})
        if name == 'cuda_ast':
            return self.read_source_ast(**args)
        if name == 'list_cuda_headers':
            return self.cuda_headers.list(self.candidate, **args)
        if name == 'read_cuda_header':
            return self.cuda_headers.read(**args)
        if name == 'read_file':
            return self.read_file(**args)
        if name == 'read_generated':
            return self.read_generated(**args)
        if name in {'propose_changes', 'edit_extensions'}:
            apply = self.propose_changes if name == 'propose_changes' else self.edit_extensions
            proposed = apply(**args)
            if proposed['changed']:
                return {**proposed, **self.validate(), 'validation_triggered': True}
            return proposed
        if name == 'compile':
            result = self.compile()
            if result.get('ok') and len(result['dsl']) > 12_000:
                dsl = result.pop('dsl')
                result.pop('dsl_path')
                result.update(dsl_lines=dsl.count('\n'), dsl_preview=dsl[:1_200])
            return {**result, 'attempt': self.attempt}
        if name == 'validate':
            return self.validate()
        if name == 'stop':
            require(args['kind'] in STOP_KINDS and args['evidence'].strip() and args['next_requirement'].strip(),
                    'stop requires concrete evidence and next requirement', 'boundary_required')
            latest = self.last_failure or self.failure
            if args['kind'] == 'no_progress' and latest.get('kind') in REPAIR_KINDS:
                state = (semantic_state(self.candidate), failure_diagnostic(latest))
                if state != self.reviewed_stop:
                    self.reviewed_stop = state
                    return LiftError('extension_invalid',
                                     'Review the reported next requirement in the current session. If it is a '
                                     'compiler change you can test, implement a coherent portion and use the resulting '
                                     'diagnostic to continue. Otherwise identify the missing evidence that prevents a '
                                     'distinct attempt and report no_progress again.',
                                     diagnostic_code='review_agent_stop', last_failure=latest,
                                     next_requirement=args['next_requirement']).record()
            self.stopped = {'ok': False, **args}
            self.stopped.update(self.stop_diagnostics('agent_reported'))
            return self.stopped
        raise LiftError('boundary_required', 'unknown tool requested')

    def instructions(self):
        return (KNOWLEDGE / 'compiler.md').read_text()

    def context(self):
        return {'rules_path': 'knowledge/compiler.md', 'failure': self.failure, 'request': self.request,
                'cuda_source': Path(self.request['source']).read_text(),
                'needs_repair': self.needs_repair, 'observations': self.observations}

    def stop_diagnostics(self, trigger):
        diagnostics = {'stop_trigger': trigger}
        failure = self.last_failure or self.failure
        if failure:
            diagnostics['last_failure'] = failure_diagnostic(failure)
        return diagnostics

    def idle(self):
        state = semantic_state(self.candidate)
        if state in self.seen_idle:
            self.stopped = {'ok': False, 'kind': 'no_progress',
                            'evidence': 'unchanged compiler and repeated response without an actionable tool call',
                            'next_requirement': 'a distinct evidence-based compiler modification plan',
                            **self.stop_diagnostics('repeated_idle')}
        self.seen_idle.add(state)
        return LiftError('extension_invalid',
                         'Use the registered tools for an evidence-based next step or stop with concrete evidence.').record()

    def invoke(self, name, args):
        # MCP clients may submit tools concurrently; candidate changes and runtime
        # acceptance must observe one ordered compiler state across all backends.
        with self._tool_lock:
            try:
                return self._invoke(name, args)
            except LiftError as exc:
                self.stopped = exc.record()
                raise

    def _invoke(self, name, args):
        from jsonschema import Draft202012Validator
        schemas = {tool['name']: tool['parameters'] for tool in TOOLS}
        require(name in schemas, 'unknown tool requested', 'boundary_required')
        errors = list(Draft202012Validator(schemas[name]).iter_errors(args))
        if errors:
            return LiftError('extension_invalid', errors[0].message[:1000]).record()
        if (self.accepted is not None or self.stopped is not None) and name not in {
                'task_context', 'inspect', 'read_file', 'cuda_ast', 'read_generated',
                'list_cuda_headers', 'read_cuda_header'}:
            return self.accepted or self.stopped
        self.check_protected()
        self.tool_calls += 1
        try:
            result = self.dispatch(name, args)
        except LiftError as exc:
            if exc.kind not in REPAIR_KINDS:
                raise
            result = exc.record()
        except (ValueError, TypeError, KeyError, SyntaxError) as exc:
            result = LiftError('extension_invalid', str(exc)[:1000]).record()
        if (name in {'compile', 'validate', 'propose_changes', 'edit_extensions'}
                and not result.get('ok') and result.get('kind') in REPAIR_KINDS):
            self.last_failure = failure_diagnostic(result)
            details = {key: value for key, value in self.last_failure.get('details', {}).items()
                       if key not in {'input_structure', 'diagnostic', 'compatibility_diagnostic'}}
            identity = {**self.last_failure, 'details': details}
            signature = (semantic_state(self.candidate), json.dumps(identity, sort_keys=True))
            if signature in self.failed_states:
                if signature in self.warned_states:
                    self.stopped = {'ok': False, 'kind': 'no_progress',
                                    'evidence': 'identical compiler state and failure repeated after explicit no-progress feedback',
                                    'next_requirement': 'a distinct evidence-based compiler modification',
                                    **self.stop_diagnostics('repeated_failure')}
                else:
                    result['next_step_required'] = 'Identical failure with unchanged code. Modify with new evidence or report no_progress.'
                    self.warned_states.add(signature)
            self.failed_states.add(signature)
        if result.get('kind') == 'source_result_mismatch':
            self.stopped = result
            return result
        if not result.get('ok') and result.get('kind') not in REPAIR_KINDS | STOP_KINDS:
            raise LiftError.from_record(result)
        return result

    def run(self, failure):
        from .config import create_backend
        self.failure = failure
        self.needs_repair = True
        backend = create_backend(self.backend, self.model)
        statistics = backend.run(self, failure)
        require(self.accepted is not None or self.stopped is not None,
                'Agent exited before validation or an evidenced stop', 'agent_protocol_failure')
        result = {**(self.accepted or self.stopped), 'agent_backend': self.backend,
                  'agent_tool_calls': self.tool_calls, **statistics}
        safe = {'initial_failure': failure, 'result': result,
                'compiler_changes': self.changes, 'observations': self.observations}
        (self.work / 'agent_result.json').write_text(json.dumps(safe, indent=2))
        return result

