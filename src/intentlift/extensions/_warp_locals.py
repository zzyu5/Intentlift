"""Checked scalar lowering for independent, duplicated CUDA warp fibres.

The intermediate program is a sequence of local assignments and warp-wide value
operations, not a recognized mathematical operator.  No statement is discarded.
"""
import itertools
import math
from intentlift.core.errors import require
from ._cuda_ast import (children, callee, callee_declaration, guard, index_values,
                        qual_type, ref_is, source_spelling, subscript, unwrap)
from .cuda import integral_literal


def peel(node):
    while node.get('kind') in {'ParenExpr', 'ExprWithCleanups', 'MaterializeTemporaryExpr'} or (
        node.get('kind') == 'ImplicitCastExpr' and node.get('castKind') in
        {'NoOp', 'LValueToRValue', 'ArrayToPointerDecay'}):
        require(len(children(node)) == 1, 'ambiguous local expression wrapper')
        node = children(node)[0]
    return node


def local(node, locals_):
    base, offset = subscript(node)
    require(ref_is(base, next((k for k in locals_ if ref_is(base, k)), None)),
            'warp cell must be a declared private array')
    require(index_values(offset, 1) == (0,), 'warp cell index must be zero')
    return base['referencedDecl']['id']


def capture(parsed, context, registry):
    fn, contract = parsed['function'], parsed['contract']
    params = contract['parameters']
    if len(params) != 2 or sorted(p['mode'] for p in params) != ['input', 'output'] or not all(
        p['dtype'] == 'f16' and len(p['shape']) == 2 for p in params):
        return None
    args = [x for x in children(fn) if x['kind'] == 'ParmVarDecl']
    if len(args) != 2 or any(p['name'] != a['name'] for p, a in zip(params, args)):
        return None
    if any(qual_type(a).replace('__restrict', '').strip() !=
           ('const half_t *' if p['mode'] == 'input' else 'half_t *') for a, p in zip(args, params)):
        return None
    source = next(p['position'] for p in params if p['mode'] == 'input')
    dest = next(p['position'] for p in params if p['mode'] == 'output')
    if params[source]['shape'] != params[dest]['shape']:
        return None
    rows, width = params[dest]['shape']
    block = contract['block']
    grid = contract['grid']
    if (width != 32 or block[1:] != [1, 1] or block[0] % width != 0
            or not 0 < block[0] <= 1024 or grid != [rows, 1, 1]
            or contract['shared_mem'] != 0):
        return None
    body = next(x for x in children(fn) if x['kind'] == 'CompoundStmt')
    statements = children(body)
    if not statements or statements[-1]['kind'] != 'IfStmt':
        return None
    bindings = {a['id']: p['position'] for a, p in zip(args, params)}
    locals_ = {}
    for stmt in statements:
        if stmt['kind'] != 'DeclStmt':
            continue
        ds = children(stmt)
        require(len(ds) == 1 and ds[0]['kind'] == 'VarDecl' and
                qual_type(ds[0]) in {'half_t[1]', 'float[1]'} and
                not ds[0].get('storageClass'), 'unsupported warp private declaration')
        decl = ds[0]
        require(not children(decl) or (len(children(decl)) == 1 and
                children(decl)[0]['kind'] == 'CXXConstructExpr' and
                not children(children(decl)[0]) and
                qual_type(children(decl)[0]) == 'half_t[1]'),
                'warp private array has an initializer')
        locals_[decl['id']] = 'f16' if qual_type(decl) == 'half_t[1]' else 'f32'
    if not locals_:
        return None
    lanes = block[0]
    blocks = list(itertools.product(*(range(n) for n in grid)))
    checked_reads = []
    checked_stores = []
    state = {}
    lines = []
    serial = 0

    def check_access(node, slot):
        base, offset = subscript(node)
        require(base['kind'] == 'DeclRefExpr' and
                bindings.get(base.get('referencedDecl', {}).get('id')) == slot,
                'warp access must bind to the expected ABI parameter')
        for b in blocks:
            actual = index_values(offset, lanes, block=b)
            require(all(actual[lane] == b[0] * width + lane % width
                        for lane in range(lanes)),
                    'warp parameter access does not cover every block and lane',
                    block=b, expected='block.x * width + lane % width')
        return offset

    def call_parts(node, name, result, arity):
        ref, values = callee(node)
        decl = callee_declaration(ref)
        require(decl['name'] == name and qual_type(node) == result and len(values) == arity,
                'unexpected resolved warp call', node_kind=node['kind'],
                expected=name, actual=decl['name'], argument_types=[qual_type(v) for v in values])
        return ref, values

    def expression(node, lane):
        node = peel(node)
        kind = node['kind']
        ty = qual_type(node)
        if kind == 'ArraySubscriptExpr':
            base, _ = subscript(node)
            if base['kind'] == 'DeclRefExpr' and base['referencedDecl']['id'] in locals_:
                key = local(node, locals_)
                require(key in state, 'warp private cell read before assignment')
                return state[key][lane]
            check_access(node, source)
            checked_reads.append(node)
            return f'arg{source}[row, {lane % width}]'
        if kind == 'FloatingLiteral':
            require(ty == 'float', 'unsupported floating literal type')
            return f'I.f32({float(node["value"])!r})'
        if kind == 'UnaryOperator' and node.get('opcode') == '-':
            require(ty == 'float', 'unsupported negation type')
            return f'(I.f32(-0.0) - {expression(children(node)[0], lane)})'
        if kind == 'CallExpr':
            ref, values = callee(node)
            decl = callee_declaration(ref)
            name = decl['name']
            if name == '__int_as_float':
                require(ty == 'float' and len(values) == 1 and
                        integral_literal(values[0]) == 0x7f800000,
                        'unsupported integer-bit float literal')
                return 'I.inf'
            if name == 'infinity':
                require(len(values) == 0 and ty in {'half_t', 'cutlass::half_t'} and
                        source_spelling(ref) == b'std::numeric_limits<half_t>::infinity',
                        'unsupported binary16 infinity source')
                return 'I.cast(I.inf, I.f16)'
            if name == '__hmax':
                call_parts(node, '__hmax', '__half', 2)
                a, b = (expression(v, lane) for v in values)
                return f'I.cast(I.maximum_num(I.cast({a}, I.f32), I.cast({b}, I.f32)), I.f16)'
            if name in {'exp2f', 'log2f'}:
                call_parts(node, name, 'float', 1)
                return f'I.{name[:-1]}({expression(values[0], lane)})'
            require(False, 'unsupported local math call', callee=name)
        if kind == 'CXXMemberCallExpr':
            member, = children(node)
            require(member['kind'] == 'MemberExpr' and len(children(member)) == 1,
                    'unsupported half member call')
            value = expression(children(member)[0], lane)
            if member.get('name') == 'to_half' and ty == 'half':
                return value
            if member.get('name') == 'operator float' and ty == 'float':
                return f'I.cast({value}, I.f32)'
            require(False, 'unsupported half member conversion')
        if kind in {'CXXConstructExpr', 'CXXFunctionalCastExpr', 'CStyleCastExpr'}:
            operand, = children(node)
            if kind == 'CXXConstructExpr':
                ctor = node.get('ctorType', {}).get('qualType', '')
                require(ty in {'half_t', 'cutlass::half_t'} and
                        (ctor.startswith('void (float)') or 'half' in ctor),
                        'unsupported half constructor', constructor=ctor)
                value = expression(operand, lane)
                return f'I.cast({value}, I.f16)' if ctor.startswith('void (float)') else value
            if kind == 'CStyleCastExpr' and ty == 'float':
                require(node.get('castKind') == 'NoOp', 'unsupported float cast',
                        cast_kind=node.get('castKind'))
                return expression(operand, lane)
            if kind == 'CStyleCastExpr' and ty in {'half_t', 'cutlass::half_t'}:
                require(node.get('castKind') == 'ConstructorConversion',
                        'unsupported half cast', cast_kind=node.get('castKind'))
            else:
                require(kind == 'CXXFunctionalCastExpr' and
                        node.get('castKind') == 'ConstructorConversion',
                        'unsupported half conversion', cast_kind=node.get('castKind'))
            return expression(operand, lane)
        if kind == 'CXXOperatorCallExpr':
            ref, values = call_parts(node, 'operator-', 'half_t', 1)
            require(source_spelling(ref) == b'-', 'unexpected overloaded unary operator')
            value = expression(values[0], lane)
            return f'I.cast(I.f32(-0.0) - I.cast({value}, I.f32), I.f16)'
        if kind == 'BinaryOperator':
            require(ty == 'float' and node.get('opcode') in {'+', '-', '*', '/'},
                    'unsupported warp binary arithmetic', node_kind=kind, dtype=ty)
            a, b = (expression(x, lane) for x in children(node))
            return f'({a} {node["opcode"]} {b})'
        require(False, 'unsupported warp scalar expression', node_kind=kind, dtype=ty)

    def assign(stmt):
        nonlocal serial
        stmt = peel(stmt)
        if stmt['kind'] == 'CXXOperatorCallExpr':
            ref, parts = call_parts(stmt, 'operator=', 'half_t', 2) if qual_type(stmt) == 'half_t' else (None, None)
            require(ref is not None and source_spelling(ref) == b'=',
                    'unsupported half assignment')
            dst, rhs = parts
        else:
            require(stmt['kind'] == 'BinaryOperator' and stmt.get('opcode') == '=' and
                    len(children(stmt)) == 2, 'unsupported warp statement', node_kind=stmt['kind'])
            dst, rhs = children(stmt)
        base, _ = subscript(dst)
        if base['kind'] == 'DeclRefExpr' and base['referencedDecl']['id'] in locals_:
            key = local(dst, locals_)
            values = [expression(rhs, lane) for lane in range(lanes)]
            serial += 1
            names = [f'v{serial}_{lane}' for lane in range(lanes)]
            lines.extend(f'{name} = {value}' for name, value in zip(names, values))
            state[key] = names
            return
        check_access(dst, dest)
        checked_stores.append(dst)
        require(len(state) > 0, 'warp output has no local result')
        values = [expression(rhs, lane) for lane in range(width)]
        return values

    def reduction(stmt):
        nonlocal serial
        stmt = peel(stmt)
        if stmt['kind'] not in {'BinaryOperator', 'CXXOperatorCallExpr'}:
            return False
        try:
            if stmt['kind'] == 'CXXOperatorCallExpr':
                ref, parts = callee(stmt)
                if callee_declaration(ref)['name'] != 'operator=':
                    return False
                dst, rhs = parts
            else:
                if stmt.get('opcode') != '=' or len(children(stmt)) != 2:
                    return False
                dst, rhs = children(stmt)
            rhs = peel(rhs)
            if rhs['kind'] != 'CallExpr':
                return False
            ref, operands = callee(rhs)
            if callee_declaration(ref)['name'] != 'run':
                return False
            key = local(dst, locals_)
            spelling = source_spelling(ref).decode()
            prefix = 'tl::AllReduce<tl::'
            require(spelling.startswith(prefix) and len(operands) == 2 and
                    operands[1]['kind'] == 'CXXDefaultArgExpr' and
                    operands[1].get('type', {}).get('qualType') in {'float *', 'cutlass::half_t *'},
                    'unsupported warp reduction binding')
            op = 'MaxOp' if locals_[key] == 'f16' else 'SumOp'
            require(spelling == f'{prefix}{op},32,1,0,tl::NamedBarrier<{lanes}>>::run',
                    'warp reduction configuration differs from static XOR tree', actual=spelling)
            init = [expression(operands[0], lane) for lane in range(width)]
            serial += 1
            names = [f'r{serial}_{lane}' for lane in range(width)]
            lines.extend(f'{name} = {value}' for name, value in zip(names, init))
            for offset in (16, 8, 4, 2, 1):
                serial += 1
                next_names = [f'r{serial}_{lane}' for lane in range(width)]
                for lane in range(width):
                    a, b = names[lane], names[lane ^ offset]
                    if op == 'MaxOp':
                        value = f'I.cast(I.maximum_num(I.cast({a}, I.f32), I.cast({b}, I.f32)), I.f16)'
                    else:
                        value = f'({a} + {b})'
                    lines.append(f'{next_names[lane]} = {value}')
                names = next_names
            state[key] = [names[lane % width] for lane in range(lanes)]
            return True
        except (KeyError, IndexError):
            require(False, 'malformed warp reduction AST')

    for stmt in statements:
        if stmt['kind'] == 'DeclStmt':
            continue
        if stmt['kind'] == 'IfStmt':
            require(stmt is statements[-1], 'warp store must be the final statement')
            for b in blocks:
                active, contents = guard(stmt, lanes, block=b)
                require(active == tuple(range(width)) and len(contents) == 1,
                        'warp output owner must be exactly the first warp in every block', block=b)
            values = assign(children(stmt)[1]['inner'][0])
            require(values is not None and len(checked_stores) == 1,
                    'warp must write exactly one global output')
        else:
            if not reduction(stmt):
                require(assign(stmt) is None, 'unguarded global store in warp body')
    require(len(checked_stores) == 1 and checked_reads,
            'warp program must have one store and at least one validated read')
    return {'parameters': params, 'shape': params[dest]['shape'], 'store': dest,
            'expression': {'op': 'warp_locals', 'lines': lines, 'values': values}}
