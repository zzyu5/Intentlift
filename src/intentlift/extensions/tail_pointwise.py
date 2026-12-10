"""Prove guarded f32 pointwise stores by enumerating active launch lanes."""
import math
from intentlift.core.errors import require
from . import cuda, signed_byte_pointwise
from ._cuda_math import capture_math
from ._cuda_ast import (INDEX_COMPARE, INDEX_OPERATORS, assignment, children,
                        index_values, qual_type, unwrap, walk)


def capture(parsed, context, registry):
    contract = parsed['contract']
    abi = contract['parameters']
    body = next(p for p in children(parsed['function']) if p['kind'] == 'CompoundStmt')
    statements = children(body)
    if (len(statements) == 6 and statements[0]['kind'] == 'DeclStmt'
            and len(children(statements[0])) == 1
            and qual_type(children(statements[0])[0]) == 'float[]'
            and statements[3]['kind'] == 'CallExpr'):
        return cuda.capture(parsed, context, registry)
    guarded = (bool(statements) and statements[-1]['kind'] == 'IfStmt'
               and all(s['kind'] == 'DeclStmt' for s in statements[:-1]))
    if (not abi or any(p['dtype'] != 'f32' for p in abi)
            or (contract['grid'] == [1, 1, 1] and not guarded)):
        return signed_byte_pointwise.capture(parsed, context, registry)
    outputs = [slot for slot, p in enumerate(abi) if p['mode'] != 'input']
    require(len(outputs) == 1 and all(p['mode'] in {'input', 'output'} for p in abi),
            'guarded pointwise requires independent inputs and one output')
    shape = tuple(abi[outputs[0]]['shape'])
    require(len(shape) in {1, 2} and all(type(d) is int and d > 0 for d in shape),
            'guarded pointwise needs a positive static member domain')
    n = math.prod(shape)
    grid, block = contract['grid'], contract['block']
    require(0 < n <= 1048576 and all(type(x) is int and 0 < x <= 1024 for x in grid)
            and block[1:] == [1, 1] and type(block[0]) is int and 0 < block[0] <= 1024
            and math.prod(grid) * block[0] <= 1048576 and contract['shared_mem'] == 0,
            'guarded pointwise launch is outside checked enumeration bounds')
    fn = parsed['function']
    params = [p for p in children(fn) if p['kind'] == 'ParmVarDecl']
    require(len(params) == len(abi), 'CUDA ABI parameter count mismatch', 'input_invalid')
    bindings = {}
    for slot, (decl, info) in enumerate(zip(params, abi)):
        ty = qual_type(decl).replace('__restrict', '').strip()
        require(ty.removeprefix('const ') == 'float *' and info['name'] == decl['name']
                and (info['mode'] == 'input' or not ty.startswith('const '))
                and len(info['shape']) in {1, 2}
                and all(type(d) is int and d > 0 for d in info['shape']),
                'guarded pointwise requires compatible f32 parameter views')
        bindings[decl['id']] = {**info, 'slot': slot}
    require(guarded, 'guarded pointwise needs pure integer locals and one guarded store')
    declarations = []
    for statement in statements[:-1]:
        require(len(children(statement)) == 1, 'expected one initialized index declaration')
        decl = children(statement)[0]
        dtype = decl.get('type', {}).get('desugaredQualType', qual_type(decl))
        require(decl['kind'] == 'VarDecl' and dtype in {'int', 'const int', 'unsigned int', 'const unsigned int'}
                and not decl.get('storageClass') and len(children(decl)) == 1,
                'guarded pointwise local must initialize one integer')
        declarations.append(decl)

    def coordinates(block_coord):
        lanes = block[0]
        locals_ = {}

        def evaluate(node):
            dtype = node.get('type', {}).get('desugaredQualType', qual_type(node))
            require(dtype in {'int', 'unsigned int', 'const int', 'const unsigned int'},
                    'unsupported guarded integer index type')
            kind = node['kind']
            if kind == 'PseudoObjectExpr':
                refs = {(p.get('referencedDecl', {}).get('name'), qual_type(p))
                        for p in walk(node) if p['kind'] == 'DeclRefExpr'}
                members = {p.get('name') for p in walk(node) if p['kind'] == 'MemberExpr'}
                if refs == {('blockDim', 'const __cuda_builtin_blockDim_t')}:
                    require(len(members) == 1 and next(iter(members)) in {
                        '__fetch_builtin_x', '__fetch_builtin_y', '__fetch_builtin_z'},
                        'expected a checked CUDA block dimension')
                    axis = next(iter(members))
                    values = (block['xyz'.index(axis[-1])],) * lanes
                else:
                    values = index_values(node, lanes, block=block_coord)
            elif kind == 'IntegerLiteral':
                values = index_values(node, lanes, block=block_coord)
            elif kind == 'DeclRefExpr':
                key = node.get('referencedDecl', {}).get('id')
                require(key in locals_, 'index refers to an unknown or uninitialized local')
                values = locals_[key]
            elif kind in {'ImplicitCastExpr', 'CStyleCastExpr', 'ParenExpr', 'ConstantExpr'}:
                require(len(children(node)) == 1 and (kind in {'ParenExpr', 'ConstantExpr'}
                        or node.get('castKind') in {'NoOp', 'IntegralCast', 'LValueToRValue'}),
                        'unsupported guarded integer cast')
                values = evaluate(children(node)[0])
            else:
                op = node.get('opcode')
                require(kind == 'BinaryOperator' and op in INDEX_OPERATORS
                        and len(children(node)) == 2, 'unsupported guarded integer expression')
                lhs, rhs = (evaluate(term) for term in children(node))
                if op in {'<<', '>>'}:
                    require(all(0 <= v < 32 for v in rhs) and all(v >= 0 for v in lhs),
                            'unsupported index shift operands')
                if op == '%':
                    require(all(v > 0 for v in rhs) and all(v >= 0 for v in lhs),
                            'unsupported index remainder operands')
                values = tuple(INDEX_OPERATORS[op](a, b) for a, b in zip(lhs, rhs))
            if dtype in {'unsigned int', 'const unsigned int'}:
                return tuple(v % (1 << 32) for v in values)
            require(all(-(1 << 31) <= v < (1 << 31) for v in values),
                    'guarded index exceeds signed 32-bit range')
            return values

        for decl in declarations:
            values = evaluate(children(decl)[0])
            if decl.get('constexpr') or qual_type(decl).startswith('const '):
                require(len(set(values)) == 1, 'constant index declaration varies by lane')
            locals_[decl['id']] = values
        branch = statements[-1]
        require(len(children(branch)) == 2, 'guard must have no else')
        condition, body = children(branch)
        condition = unwrap(condition)
        require(condition['kind'] == 'BinaryOperator' and condition.get('opcode') in INDEX_COMPARE
                and body['kind'] == 'CompoundStmt', 'expected a pure integer output guard')
        lhs, rhs = (evaluate(term) for term in children(condition))
        active = tuple(i for i, (a, b) in enumerate(zip(lhs, rhs))
                       if INDEX_COMPARE[condition['opcode']](a, b))
        require(len(children(body)) == 1, 'guarded pointwise needs one assignment')
        destination, value = assignment(children(body)[0])
        return active, destination, value, evaluate

    stores = []
    for bx in range(grid[0]):
        for by in range(grid[1]):
            for bz in range(grid[2]):
                block_coord = (bx, by, bz)
                active, destination, value, evaluate = coordinates(block_coord)
                stores.append((active, destination, value, evaluate))

    def access(node, mode):
        node = unwrap(node)
        require(node['kind'] == 'ArraySubscriptExpr', 'guarded member access must be a direct subscript')
        base, index = children(node)
        base = unwrap(base)
        require(base['kind'] == 'DeclRefExpr' and base['referencedDecl']['id'] in bindings,
                'guarded member must access an ABI parameter')
        info = bindings[base['referencedDecl']['id']]
        require(info['mode'] == mode, 'guarded member access effect mismatch')
        values = []
        for active, _, _, evaluate in stores:
            indices = evaluate(index)
            values.extend(indices[i] for i in active)
        require(all(0 <= x < math.prod(info['shape']) for x in values),
                'active guarded member index exceeds its view')
        return info, tuple(values)

    first_dest, first_value = stores[0][1:3]
    target, targets = access(first_dest, 'output')
    require(target['slot'] == outputs[0] and len(targets) == n
            and sorted(targets) == list(range(n)),
            'active guarded stores must cover output exactly once')
    require(all(dest is first_dest and value is first_value for _, dest, value, _ in stores),
            'guarded stores must share one expression')

    def expression(node):
        node = unwrap(node)
        require(qual_type(node) in {'float', 'const float'}, 'guarded expression must be f32')
        if node['kind'] == 'ArraySubscriptExpr':
            info, indices = access(node, 'input')
            axes = cuda.member_axes(indices, tuple(info['shape']), targets, shape, allow_transpose=True)
            return {'op': 'read', 'slot': info['slot'], 'axes': axes}
        if node['kind'] == 'FloatingLiteral':
            number = float(node['value'])
            require(math.isfinite(number), 'guarded literal must be finite')
            return {'op': 'literal', 'value': number}
        if node['kind'] == 'UnaryOperator' and node.get('opcode') in {'+', '-'}:
            operand = expression(children(node)[0])
            return operand if node['opcode'] == '+' else {'op': 'neg', 'args': [operand]}
        if node['kind'] == 'CallExpr':
            return capture_math(node, expression)
        require(node['kind'] == 'BinaryOperator' and node.get('opcode') in registry.binary
                and len(children(node)) == 2, 'unsupported guarded f32 expression')
        rule = registry.binary[node['opcode']]
        require(rule['spelling'] == node['opcode'], 'guarded operator spelling mismatch')
        return {'op': rule['intent'], 'spelling': rule['spelling'],
                'args': [expression(term) for term in children(node)]}

    return {'parameters': abi, 'shape': shape, 'store': target['slot'],
            'expression': expression(first_value)}


def register(registry):
    registry.stage('cuda.tail_pointwise', 'cuda_ast', 'pointwise', capture)
