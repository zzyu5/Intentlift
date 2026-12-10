"""External Agent invocation via the same MCP tools; no model authentication."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from .host import AgentHost, TOOLS, REPAIR_KINDS
from .context import prepare_request
from ..core.errors import LiftError, failure_diagnostic
from ..validation.runtime import RuntimeValidator, add_input_arguments


def dispatch_for(host):
    def dispatch(request):
        if request['method'] == 'list':
            return TOOLS
        if request['method'] == 'instructions':
            return host.instructions()
        return host.invoke(request['name'], request.get('arguments', {}))
    return dispatch


class McpBackend:
    def __init__(self, model=None):
        pass

    def run(self, host, failure):
        from .mcp_bridge import serve
        serve(dispatch_for(host))
        return {'agent_api_calls': None, 'agent_controller': 'external-mcp-client'}


def standalone():
    parser = argparse.ArgumentParser(description='Intentlift controlled compiler tools over MCP stdio')
    add_input_arguments(parser)
    parser.add_argument('--clang', default=shutil.which('clang++'))
    parser.add_argument('--cuda-path', default='/usr/local/cuda-12.8')
    parser.add_argument('--nvcc', default='/usr/local/cuda/bin/nvcc')
    parser.add_argument('--dsl-backend', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix='intentlift-mcp-') as temporary:
            validator = RuntimeValidator.from_args(args)
            host = AgentHost(prepare_request(validator, args.clang, args.cuda_path), validator,
                             Path(temporary), backend='mcp')
            host.needs_repair = False
            initial = host.validate()
            if not initial.get('ok') and initial.get('kind') not in REPAIR_KINDS:
                raise LiftError.from_record(initial, default_message='compiler unavailable')
            host.needs_repair = not initial.get('ok')
            host.failure = {k: v for k, v in initial.items() if k not in {'dsl', 'dsl_path'}}
            from .mcp_bridge import serve
            serve(dispatch_for(host))
            result = host.accepted or host.stopped or {'ok': False, 'kind': 'client_disconnected'}
            summary = {'ok': result['ok'], 'kind': result.get('kind'), 'agent_tool_calls': host.tool_calls}
            if not result['ok']:
                summary.update(failure_diagnostic(result))
            summary.update({key: result[key] for key in ('stop_trigger', 'last_failure') if key in result})
        summary['temporary_artifacts_removed'] = not Path(temporary).exists()
        print(json.dumps(summary), file=sys.stderr)
        return 0
    except LiftError as exc:
        print(json.dumps(exc.record()), file=sys.stderr)
        return 1
