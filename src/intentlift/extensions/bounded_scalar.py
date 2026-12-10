"""Finite scalar control lowering with declaration-bound device calls.

Control values are integers; FP32 values are immutable expression trees.
All launch instances are interpreted before memory coordinates are substituted.
"""
import math
import itertools
from ._cuda_ast import children, qual_type, walk, callee, callee_declaration, INDEX_OPERATORS, INDEX_COMPARE
from . import half_cast_syntax


class Unmatched(Exception):
    pass


def check(ok):
    if not ok:
        raise Unmatched()


def ty(n):
    return (qual_type(n) or '').replace('__restrict', '').removeprefix('const ').strip()


def integer(v):
    check(type(v) in {int, bool})
    return int(v)


def checked(v, t):
    check(t in {'int', 'unsigned int', 'bool'})
    if t == 'bool': return bool(v)
    check(-(1 << 31) <= v < (1 << 31) if t == 'int' else 0 <= v < (1 << 32))
    return v


def literal(v):
    return {'op': 'literal', 'value': float(v)}


def binary(op, a, b):
    return {'op': 'binary', 'spelling': op, 'args': [a, b]}


def capture_scalar(parsed):
    c = parsed['contract']; abi = c['parameters']; fn = parsed['function']
    ps = [p for p in children(fn) if p.get('kind') == 'ParmVarDecl']
    outs = [i for i, a in enumerate(abi) if a['mode'] == 'output']
    check(abi and len(ps) == len(abi) and len(outs) == 1)
    check(all(a['dtype'] == 'f32' and a['mode'] in {'input', 'output'}
              and ty(p) == 'float *' and a['name'] == p.get('name')
              and not (a['mode'] == 'output' and (qual_type(p) or '').startswith('const '))
              and 1 <= len(a['shape']) <= 2 and all(type(d) is int and d > 0 for d in a['shape'])
              for a, p in zip(abi, ps)))
    out = outs[0]; shape = tuple(abi[out]['shape']); n = math.prod(shape)
    grid, block = c['grid'], c['block']
    check(c['shared_mem'] == 0 and n <= 4096
          and all(type(v) is int and v > 0 for v in grid + block)
          and math.prod(grid) * math.prod(block) <= 65536)
    body = next((z for z in children(fn) if z.get('kind') == 'CompoundStmt'), None)
    check(body is not None)
    writes = {}; budget = [0]; functions = parsed.get('device_functions', {})

    def run(bcoord, tcoord):
        launch = {'blockIdx': bcoord, 'threadIdx': tcoord,
                  'blockDim': tuple(block), 'gridDim': tuple(grid)}
        env = {p['id']: ('pointer', i, 0) for i, p in enumerate(ps)}
        stack = []

        def ptr(v):
            return isinstance(v, tuple) and len(v) == 3 and v[0] == 'pointer'

        def location(x):
            cs = children(x); k = x.get('kind')
            if k == 'ParenExpr':
                check(len(cs) == 1); return location(cs[0])
            if k == 'ArraySubscriptExpr':
                check(len(cs) == 2); p = value(cs[0]); i = integer(value(cs[1]))
                check(ptr(p)); return p[1], p[2] + i
            if k == 'UnaryOperator' and x.get('opcode') == '*':
                check(len(cs) == 1); p = value(cs[0]); check(ptr(p)); return p[1:]
            raise Unmatched()

        def access(x, writing=False):
            s, a = location(x)
            check(ty(x) == 'float' and 0 <= a < math.prod(abi[s]['shape']))
            check(abi[s]['mode'] == ('output' if writing else 'input'))
            return s, a

        def operation(op, a, b, x, operands):
            if ptr(a):
                check(op in {'+', '-'} and ty(x) == 'float *')
                return ('pointer', a[1], a[2] + (1 if op == '+' else -1) * integer(b))
            if type(a) in {int, bool} and type(b) in {int, bool}:
                if op in INDEX_COMPARE: return INDEX_COMPARE[op](a, b)
                check(op in INDEX_OPERATORS and op != '/')
                check(op not in {'<<', '>>'} or a >= 0 and 0 <= b < 32)
                check(op != '%' or a >= 0 and b > 0)
                return checked(INDEX_OPERATORS[op](a, b), ty(x))
            check(ty(x) == 'float' and all(ty(z) == 'float' for z in operands)
                  and op in {'+', '-', '*', '/'} and isinstance(a, dict) and isinstance(b, dict))
            return binary(op, a, b)

        def value(x):
            k = x.get('kind'); cs = children(x); t = ty(x)
            if k in {'ParenExpr', 'ConstantExpr'}:
                check(len(cs) == 1); return value(cs[0])
            if k in {'ImplicitCastExpr', 'CStyleCastExpr', 'CXXStaticCastExpr'}:
                check(len(cs) == 1); ck = x.get('castKind'); v = value(cs[0])
                if ck in {'NoOp', 'LValueToRValue'}:
                    check(t == ty(cs[0])); return v
                if ck == 'IntegralCast':
                    z = integer(v)
                    return checked(z % (1 << 32) if t == 'unsigned int' else z, t)
                if ck == 'IntegralToFloating':
                    check(t == 'float'); return literal(integer(v))
                raise Unmatched()
            if k == 'IntegerLiteral': return checked(int(x['value']), t)
            if k == 'FloatingLiteral':
                check(t == 'float' and math.isfinite(float(x['value']))); return literal(x['value'])
            if k == 'DeclRefExpr':
                key = x.get('referencedDecl', {}).get('id')
                check(key in env and env[key] is not None); return env[key]
            if k == 'PseudoObjectExpr':
                refs = {(z.get('referencedDecl', {}).get('name'), qual_type(z))
                        for z in walk(x) if z.get('kind') == 'DeclRefExpr'}
                axes = {z.get('name') for z in walk(x) if z.get('kind') == 'MemberExpr'}
                check(len(refs) == len(axes) == 1)
                name, dtype = next(iter(refs)); axis = next(iter(axes))
                check(name in launch and dtype == 'const __cuda_builtin_' + name + '_t'
                      and axis in {'__fetch_builtin_x', '__fetch_builtin_y', '__fetch_builtin_z'})
                return launch[name]['xyz'.index(axis[-1])]
            if k == 'UnaryOperator' and x.get('opcode') == '&':
                check(len(cs) == 1 and t == 'float *'); s, a = location(cs[0])
                check(0 <= a <= math.prod(abi[s]['shape'])); return ('pointer', s, a)
            if k == 'ArraySubscriptExpr' or k == 'UnaryOperator' and x.get('opcode') == '*':
                s, a = access(x); return {'op': 'address_read', 'slot': s, 'address': a}
            if k == 'BinaryOperator':
                check(len(cs) == 2)
                op = x.get('opcode'); a = value(cs[0])
                if op in {'&&', '||'}:
                    a = integer(a)
                    return bool(integer(value(cs[1]))) if (a if op == '&&' else not a) else bool(a)
                return operation(op, a, value(cs[1]), x, cs)
            if k == 'ConditionalOperator':
                check(len(cs) == 3); return value(cs[1] if integer(value(cs[0])) else cs[2])
            raise Unmatched()

        def assign(dst, v):
            if dst.get('kind') == 'DeclRefExpr':
                key = dst.get('referencedDecl', {}).get('id'); check(key in env)
                check(ty(dst) in {'int', 'unsigned int', 'float'}); env[key] = v; return
            s, a = access(dst, True)
            check(s == out and a not in writes and isinstance(v, dict))
            writes[a] = v

        def statement(x):
            budget[0] += 1; check(budget[0] <= 2000000)
            k = x.get('kind'); cs = children(x)
            if k == 'CompoundStmt':
                for z in cs: statement(z)
                return
            if k == 'DeclStmt':
                for d in cs:
                    ds = children(d)
                    check(d.get('kind') == 'VarDecl' and not d.get('storageClass')
                          and ty(d) in {'float', 'int', 'unsigned int', 'float *'} and len(ds) <= 1)
                    env[d['id']] = value(ds[0]) if ds else None
                return
            if k == 'ForStmt':
                # Raw Clang slots include the absent condition-variable node.
                raw = x.get('inner', [])
                check(len(raw) == 5 and not raw[1].get('kind')
                      and all(raw[i].get('kind') for i in (0, 2, 3, 4)))
                statement(raw[0]); count = 0
                while integer(value(raw[2])):
                    count += 1; check(count <= 8192)
                    statement(raw[4]); statement(raw[3])
                return
            if k == 'IfStmt':
                check(len(cs) in {2, 3})
                if integer(value(cs[0])): statement(cs[1])
                elif len(cs) == 3: statement(cs[2])
                return
            if k == 'UnaryOperator' and x.get('opcode') in {'++', '--'}:
                check(len(cs) == 1)
                assign(cs[0], checked(integer(value(cs[0])) + (1 if x['opcode'] == '++' else -1), ty(x)))
                return
            if k == 'BinaryOperator' and x.get('opcode') == '=':
                check(len(cs) == 2); assign(cs[0], value(cs[1])); return
            if k == 'CompoundAssignOperator':
                check(len(cs) == 2 and x.get('opcode') in {'+=', '-=', '*=', '/='}
                      and cs[0].get('kind') == 'DeclRefExpr')
                assign(cs[0], operation(x['opcode'][0], value(cs[0]), value(cs[1]), x, cs)); return
            if k == 'CallExpr':
                ref, args = callee(x); decl = callee_declaration(ref); key = decl.get('id')
                check(key in functions and key not in stack and len(stack) < 16 and ty(x) == 'void')
                definition = functions[key]
                formals = [z for z in children(definition) if z.get('kind') == 'ParmVarDecl']
                target = next((z for z in children(definition) if z.get('kind') == 'CompoundStmt'), None)
                check(target is not None and len(formals) == len(args)
                      and all(ty(p) == ty(a) and ty(p) in {'float *', 'int', 'unsigned int', 'float'}
                              for p, a in zip(formals, args)))
                vals = [value(a) for a in args]; saved = dict(env)
                env.clear(); env.update({p['id']: v for p, v in zip(formals, vals)})
                stack.append(key); statement(target); stack.pop()
                env.clear(); env.update(saved); return
            raise Unmatched()

        statement(body)

    for b in itertools.product(*(range(v) for v in grid)):
        for t in itertools.product(*(range(v) for v in block)): run(b, t)
    check(sorted(writes) == list(range(n)))

    def coordinates(a, dims):
        result = []
        for d in reversed(dims): result.append(a % d); a //= d
        return tuple(reversed(result))

    # Substitution is checked separately at every read in every output tree.
    # Equal coordinates become domain variables; all other coordinates stay fixed.
    names = ('i',) if len(shape) == 1 else ('row', 'col')
    def normalize(v, pos):
        if v['op'] == 'address_read':
            dims = tuple(abi[v['slot']]['shape']); actual = coordinates(v['address'], dims)
            owner = coordinates(pos, shape)
            mapped = tuple(names[i] if dims == shape and z == owner[i] else z for i, z in enumerate(actual))
            return {'op': 'fixed_read', 'slot': v['slot'], 'coordinates': mapped}
        return {**v, **({'args': [normalize(a, pos) for a in v['args']]} if 'args' in v else {})}
    runs = []
    for pos in range(n):
        v = normalize(writes[pos], pos)
        if runs and runs[-1]['value'] == v: runs[-1]['end'] = pos + 1
        else: runs.append({'end': pos + 1, 'value': v})
    return {'parameters': abi, 'shape': shape, 'store': out,
            'expression': {'op': 'bounded_half', 'runs': runs}}


def capture(parsed, context, registry):
    try:
        return capture_scalar(parsed)
    except Unmatched:
        return half_cast_syntax.capture(parsed, context, registry)


def register(registry):
    registry.stage('cuda.bounded_scalar_or_members', 'cuda_ast', 'pointwise', capture)
