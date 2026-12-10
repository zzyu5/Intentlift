"""Normalize the transparent Clang wrapper around a resolved half-to-float call.

Only when the complete conversion is verified in its actual expression position.
"""
import copy
from ._cuda_ast import children, qual_type
from . import _warp_locals


def capture(parsed, context, registry):
    params = parsed['contract']['parameters']
    if len(params) != 2 or sorted(p['mode'] for p in params) != ['input', 'output'] or not all(
            p['dtype'] == 'f16' and len(p['shape']) == 2 for p in params):
        return None
    clean = copy.deepcopy(parsed)
    def visit(node):
        if not isinstance(node, dict) or 'kind' not in node:
            return
        for part in children(node):
            visit(part)
        if (node['kind'] == 'ImplicitCastExpr' and
                node.get('castKind') == 'UserDefinedConversion' and
                qual_type(node) == 'float' and len(children(node)) == 1):
            call = children(node)[0]
            if (call['kind'] == 'CXXMemberCallExpr' and qual_type(call) == 'float'
                    and len(children(call)) == 1 and
                    children(call)[0]['kind'] == 'MemberExpr' and
                    children(call)[0].get('name') == 'operator float'):
                node.clear()
                node.update(call)
    visit(clean['function'])
    return _warp_locals.capture(clean, context, registry)
