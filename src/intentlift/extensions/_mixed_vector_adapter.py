"""Normalize vector constructor spelling and inline pure scalar tail locals.

The vector/tail capture proves ownership and mapping on the complete launch;
this adapter only substitutes SSA-like initialized f32 locals in the tail.
"""
import copy
from ._cuda_ast import children, qual_type
from . import _mixed_vector_tail


def _inline_tail(body):
    statements = children(body)
    if len(statements) < 2 or statements[-1].get('kind') != 'BinaryOperator' or statements[-1].get('opcode') != '=' or len(children(statements[-1])) != 2:
        return False
    # The checked capture expects its first local to be a direct ABI read.
    head = statements[0]
    if head.get('kind') != 'DeclStmt' or len(children(head)) != 1:
        return False
    first = children(head)[0]
    if first.get('kind') != 'VarDecl' or qual_type(first) != 'float' or len(children(first)) != 1:
        return False
    values = {}
    def substitute(node):
        if not isinstance(node, dict):
            return
        if node.get('kind') == 'DeclRefExpr':
            key = node.get('referencedDecl', {}).get('id')
            if key in values:
                node.clear()
                node.update(copy.deepcopy(values[key]))
                return
        for child in children(node):
            substitute(child)
    for statement in statements[1:-1]:
        if statement.get('kind') != 'DeclStmt' or len(children(statement)) != 1:
            return False
        decl = children(statement)[0]
        if (decl.get('kind') != 'VarDecl' or qual_type(decl) != 'float'
                or len(children(decl)) != 1 or decl.get('storageClass') or decl['id'] in values):
            return False
        initializer = copy.deepcopy(children(decl)[0])
        substitute(initializer)
        values[decl['id']] = initializer
    # Keep the first local intact: the checked capture resolves its read over
    # all active tail iterations, not merely the first block.
    assignment = statements[-1]
    lhs, rhs = children(assignment)
    # Do not substitute into a destination or accept a local as destination.
    if any(n.get('kind') == 'DeclRefExpr' and n.get('referencedDecl', {}).get('id') in values
           for n in _walk(lhs)):
        return False
    substitute(rhs)
    body['inner'] = [head, assignment]
    return True


def _walk(node):
    yield node
    for child in children(node):
        yield from _walk(child)


def capture(parsed, context, registry):
    fn = parsed['function']
    body = next((x for x in children(fn) if x['kind'] == 'CompoundStmt'), None)
    if body is None or [x['kind'] for x in children(body)] != ['DeclStmt', 'DeclStmt', 'IfStmt', 'ForStmt']:
        return None
    # Check the ABI and loop structure before normalizing anything.  Non-f32
    # and non-mixed kernels must be left for the next normal capture stage.
    abi = parsed['contract']['parameters']
    params = [x for x in children(fn) if x['kind'] == 'ParmVarDecl']
    if len(params) != len(abi) or len(params) < 2 or any(
        p['dtype'] != 'f32' or len(p['shape']) != 1 or p['mode'] not in {'input', 'output'}
        or p['name'] != d['name'] or qual_type(d).replace('const ', '').replace('__restrict', '').strip() != 'float *'
        or (p['mode'] == 'output' and qual_type(d).startswith('const '))
        for p, d in zip(abi, params)
    ) or sum(p['mode'] == 'output' for p in abi) != 1:
        return None
    loop = children(children(body)[-1])
    if len(loop) != 5 or loop[4].get('kind') != 'CompoundStmt':
        return None
    clone = copy.deepcopy(parsed)
    for param in children(clone['function']):
        if param['kind'] == 'ParmVarDecl':
            for field in ('qualType', 'desugaredQualType'):
                if field in param.get('type', {}):
                    param['type'][field] = param['type'][field].replace('__restrict', '').replace('  ', ' ').strip()
    stmts = children(next(x for x in children(clone['function']) if x['kind'] == 'CompoundStmt'))
    branch = children(stmts[2])[1]
    for stmt in children(branch):
        if stmt['kind'] != 'DeclStmt':
            continue
        for d in children(stmt):
            if d['kind'] != 'VarDecl' or qual_type(d) != 'float4' or len(children(d)) != 1:
                continue
            node = children(d)[0]
            if node['kind'] == 'CXXConstructExpr' and not children(node) and node.get('ctorType', {}).get('qualType') == 'void () noexcept':
                d['inner'] = []
                d.pop('init', None)
    tail = children(children(stmts[-1])[-1]) if children(stmts[-1])[-1].get('kind') == 'CompoundStmt' else []
    if len(tail) > 2 and not _inline_tail(children(stmts[-1])[-1]):
        return None
    return _mixed_vector_tail.capture(clone, context, registry)
