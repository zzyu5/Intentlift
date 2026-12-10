"""Inline proven constant locals before bounded grid-stride ownership analysis.

Only a single for-loop preceded by immutable, literal-derived scalar declarations is
rewritten. Other schedules and nonconstant locals remain with their existing owners.
"""
import copy
from ._cuda_ast import children, qual_type

_INTEGER = {'int', 'unsigned int', 'size_t', 'unsigned long', 'unsigned long long'}

def _constant(node, known):
    kind = node.get('kind')
    if kind in {'IntegerLiteral', 'FloatingLiteral'}:
        return copy.deepcopy(node)
    if kind == 'DeclRefExpr':
        key = node.get('referencedDecl', {}).get('id')
        return copy.deepcopy(known[key]) if key in known else None
    if kind in {'ConstantExpr', 'ParenExpr', 'ImplicitCastExpr', 'CStyleCastExpr'}:
        args = children(node)
        if len(args) != 1 or (kind in {'ImplicitCastExpr', 'CStyleCastExpr'} and
                node.get('castKind') not in {'NoOp', 'LValueToRValue', 'IntegralCast'}):
            return None
        child = _constant(args[0], known)
        if child is None:
            return None
        if kind in {'ConstantExpr', 'ParenExpr'}:
            return child
        result = copy.deepcopy(node)
        result['inner'] = [child]
        return result
    return None

def _substitute(node, known):
    if not isinstance(node, dict):
        return
    if node.get('kind') == 'DeclRefExpr':
        key = node.get('referencedDecl', {}).get('id')
        if key in known:
            replacement = copy.deepcopy(known[key])
            node.clear()
            node.update(replacement)
            return
    for child in children(node):
        _substitute(child, known)

def run(parsed, context, registry):
    fn = parsed['function']
    body = next((x for x in children(fn) if x.get('kind') == 'CompoundStmt'), None)
    if body is None:
        return parsed
    stmts = children(body)
    if len(stmts) < 2 or stmts[-1].get('kind') != 'ForStmt' or any(
            s.get('kind') != 'DeclStmt' for s in stmts[:-1]):
        return parsed
    known = {}
    for stmt in stmts[:-1]:
        decls = children(stmt)
        if len(decls) != 1:
            return parsed
        decl = decls[0]
        ty = qual_type(decl)
        if (decl.get('kind') != 'VarDecl' or not (decl.get('constexpr') or
                (isinstance(ty, str) and ty.startswith('const '))) or
                not isinstance(ty, str) or ty.removeprefix('const ') not in _INTEGER | {'float'} or
                len(children(decl)) != 1 or decl.get('storageClass')):
            return parsed
        value = _constant(children(decl)[0], known)
        if value is None:
            return parsed
        known[decl['id']] = value
    result = copy.deepcopy(parsed)
    fresh_body = next(x for x in children(result['function']) if x.get('kind') == 'CompoundStmt')
    loop = children(fresh_body)[-1]
    _substitute(loop, known)
    fresh_body['inner'] = [loop]
    return result

def register(registry):
    registry.stage('cuda.const_grid_locals', 'cuda_ast', 'cuda_ast', run)
