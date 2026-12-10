"""Read-only evidence from the active include graph of this session's CUDA input."""
from itertools import islice
from pathlib import Path

from ..core.errors import LiftError
from ..core.sandbox import compiler_worker


HEADER_SUFFIXES = {'.h', '.hh', '.hpp', '.hxx', '.cuh', '.inl', '.inc', '.ipp'}
PAGE_SIZE = 32


class CudaHeaders:
    def __init__(self, request):
        self.request = request
        self.paths = None

    def discover(self, candidate):
        source = Path(self.request['source']).resolve()
        roots = [Path(directory).resolve() for directory in self.request['include_dirs']]
        roots.extend([source.parent, (Path(self.request['cuda_path']) / 'include').resolve()])
        forced = {Path(name).resolve() for name in self.request.get('force_includes', [])}
        result = compiler_worker({**self.request, 'action': 'cuda_dependencies', 'extension_root': str(candidate)})
        if not result['ok']:
            raise LiftError.from_record(result)
        paths = {}
        for name in result['paths']:
            path = Path(name).resolve()
            if path.suffix not in HEADER_SUFFIXES or not path.is_file():
                continue
            root = next((root for root in roots if path.is_relative_to(root)), None)
            if root is not None or path in forced:
                label = str(path.relative_to(root)) if root is not None else path.name
                paths.setdefault(path, label)
        self.paths = tuple(paths.items())

    def list(self, candidate, query, offset):
        if self.paths is None:
            self.discover(candidate)
        matches = ({'index': index, 'name': label} for index, (_, label) in enumerate(self.paths)
                   if query in label)
        page = list(islice(matches, offset, offset + PAGE_SIZE + 1))
        return {'ok': True, 'headers': page[:PAGE_SIZE],
                'next_offset': offset + PAGE_SIZE if len(page) > PAGE_SIZE else None}

    def read(self, index, query, offset):
        if self.paths is None or not 0 <= index < len(self.paths):
            return LiftError('extension_invalid', 'select a header index from list_cuda_headers', index=index).record()
        path, label = self.paths[index]
        if path.resolve() != path or not path.is_file():
            return LiftError('extension_invalid', 'CUDA header changed since discovery', header=label).record()
        with path.open(encoding='utf-8', errors='replace') as source:
            lines = ({'line': line, 'text': text.rstrip('\n')[:500]}
                     for line, text in enumerate(source, 1) if query in text)
            page = list(islice(lines, offset, offset + PAGE_SIZE + 1))
        return {'ok': True, 'name': label, 'lines': page[:PAGE_SIZE],
                'next_offset': offset + PAGE_SIZE if len(page) > PAGE_SIZE else None}
