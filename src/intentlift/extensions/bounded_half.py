"""Bounded typed member interpretation, including opaque packed transport.

float4 is only a 16-byte transport here, never floating arithmetic. Private
aliases and global accesses retain scalar-half offsets until ownership proof.
"""
import math
import itertools
from intentlift.core.errors import LiftError, require
from ._cuda_ast import children, qual_type, walk, callee, callee_declaration, INDEX_OPERATORS, INDEX_COMPARE
from . import segmented_dot_pipeline


def need(ok, text, **details):
    require(ok, text, kind='capability_missing', **details)


def ty(x):
    t = (qual_type(x) or '').removeprefix('const ').replace('__restrict', '').strip()
    return t


def width(x):
    return {'half': 1, '__half': 1, 'half2': 2, '__half2': 2, 'float4': 8}.get(ty(x), 0)


def pw(x):
    t = ty(x)
    return {'half *': 1, '__half *': 1, 'half2 *': 2, '__half2 *': 2, 'float4 *': 8}.get(t, 0)


def cast(t, v): return {'op': 'cast', 'dtype': t, 'args': [v]}
def lit(v): return {'op': 'literal', 'value': float(v)}
def binop(op, a, b): return {'op': 'binary', 'spelling': op, 'args': [a, b]}


def capture_half(parsed, context, registry):
    c = parsed['contract']; abi = c['parameters']; fn = parsed['function']
    ps = [x for x in children(fn) if x.get('kind') == 'ParmVarDecl']
    outs = [i for i, a in enumerate(abi) if a['mode'] == 'output']
    if (not abi or len(ps) != len(abi) or len(outs) != 1 or
        any(a['dtype'] != 'f16' or a['mode'] not in {'input', 'output'} for a in abi)):
        return None
    for p, a in zip(ps, abi):
        if (ty(p) not in {'half *', '__half *'} or p.get('name') != a['name'] or
            (a['mode'] == 'output' and (qual_type(p) or '').startswith('const ')) or
            not 1 <= len(a['shape']) <= 2 or any(type(d) is not int or d <= 0 for d in a['shape'])):
            return None
    body = next((x for x in children(fn) if x.get('kind') == 'CompoundStmt'), None)
    if body is None or not any(x.get('kind') in {'ForStmt', 'WhileStmt'} for x in walk(body)):
        return None
    grid, block = c['grid'], c['block']; out = outs[0]; shape = tuple(abi[out]['shape']); n = math.prod(shape)
    need(c['shared_mem'] == 0 and grid[1:] == [1, 1] and block[1:] == [1, 1]
         and all(type(v) is int and 0 < v <= 1024 for v in grid + block)
         and math.prod(grid) * math.prod(block) <= 65536 and n <= 4096,
         'bounded half launch exceeds proof bounds')
    bindings = {p['id']: i for i, p in enumerate(ps)}
    writes = {}; budget = [0]
    constants = parsed.get('constants', {})

    def thread(bx, lane):
        env = {}; local = {}
        launch = {'blockIdx': (bx, 0, 0), 'threadIdx': (lane, 0, 0), 'blockDim': tuple(block), 'gridDim': tuple(grid)}
        def ptr(v): return isinstance(v, dict) and v.get('ptr') is True
        def integer(x):
            v = value(x)
            need(type(v) in {int, bool}, 'control or address depends on floating input', node_kind=x.get('kind'))
            return v
        def checked(v, t):
            need(t in {'int', 'unsigned int'} and (0 <= v < 1 << 32 if t == 'unsigned int' else -(1 << 31) <= v < 1 << 31),
                 'bounded half integer overflow', dtype=t, actual=v)
            return v
        def location(x):
            k = x.get('kind'); cs = children(x)
            if k in {'ParenExpr', 'ImplicitCastExpr'}:
                need(len(cs) == 1 and (k == 'ParenExpr' or x.get('castKind') in {'NoOp', 'LValueToRValue'}), 'unsupported lvalue wrapper')
                return location(cs[0])
            if k == 'ArraySubscriptExpr':
                need(len(cs) == 2, 'invalid subscript arity')
                p = value(cs[0]); i = integer(cs[1]); need(ptr(p), 'subscript requires bound pointer')
                return {**p, 'offset': p['offset'] + i * p['width']}
            if k == 'UnaryOperator' and x.get('opcode') == '*':
                p = value(cs[0]); need(ptr(p), 'dereference requires bound pointer'); return p
            need(False, 'unsupported memory lvalue', node_kind=k)
        def access(x, writing=False):
            p = location(x); s, off, w = p['slot'], p['offset'], p['width']
            extent = len(local[s]) if p['space'] == 'private' else math.prod(abi[s]['shape'])
            need(width(x) == w and off >= 0 and off + w <= extent and off % w == 0,
                 'packed memory address or lane width invalid', address=off, lanes=w, extent=extent)
            if p['space'] == 'global':
                need(abi[s]['mode'] == ('output' if writing else 'input'), 'memory effect violates independent ABI', slot=s)
            return p
        def load(x):
            p = access(x); s, off, w = p['slot'], p['offset'], p['width']
            if p['space'] == 'private':
                vs = tuple(local[s][off:off+w]); need(all(v is not None for v in vs), 'read of uninitialized private lane')
            else:
                vs = tuple({'op': 'address_read', 'slot': s, 'address': off+i} for i in range(w))
            return vs[0] if w == 1 else vs
        def value(x):
            k = x.get('kind'); t = ty(x); cs = children(x)
            if k in {'ParenExpr', 'ConstantExpr', 'ExprWithCleanups', 'MaterializeTemporaryExpr', 'CXXBindTemporaryExpr'}:
                need(len(cs) == 1, 'expression wrapper arity', node_kind=k); return value(cs[0])
            if k in {'ImplicitCastExpr', 'CXXStaticCastExpr', 'CXXFunctionalCastExpr', 'CStyleCastExpr', 'CXXReinterpretCastExpr'}:
                need(len(cs) == 1, 'cast arity'); ck = x.get('castKind'); v = value(cs[0])
                if ck in {'NoOp', 'LValueToRValue', 'ConstructorConversion', 'UserDefinedConversion'}:
                    need(t == ty(cs[0]) or (width(x) == width(cs[0]) and width(x) in {1, 2}) or ck in {'ConstructorConversion', 'UserDefinedConversion'},
                         'non-equivalent wrapper', cast_kind=ck, source_type=ty(cs[0]), result_type=t)
                    return v
                if ck == 'IntegralCast':
                    need(type(v) in {int, bool}, 'noninteger integral cast'); return checked(int(v) % (1 << 32) if t == 'unsigned int' else int(v), t)
                if ck == 'IntegralToFloating':
                    need(type(v) in {int, bool} and t == 'float', 'unsupported integral to floating conversion'); return lit(v)
                if ck == 'BitCast':
                    need(ptr(v) and pw(x) and pw(cs[0]) and v['offset'] % pw(x) == 0,
                         'unsupported packed transport cast', cast_kind=ck, source_type=ty(cs[0]), result_type=t)
                    return {**v, 'width': pw(x)}
                need(False, 'unsupported half conversion', cast_kind=ck, source_type=ty(cs[0]), result_type=t)
            if k == 'IntegerLiteral': return checked(int(x['value']), t)
            if k == 'FloatingLiteral':
                need(t == 'float' and math.isfinite(float(x['value'])), 'expected finite f32 literal'); return lit(x['value'])
            if k == 'DeclRefExpr':
                key = x.get('referencedDecl', {}).get('id')
                if key in bindings: return {'ptr': True, 'space': 'global', 'slot': bindings[key], 'offset': 0, 'width': 1}
                if key in local:
                    need(all(v is not None for v in local[key]), 'uninitialized packed transport'); return tuple(local[key])
                if key in env: return env[key]
                d = constants.get(key)
                need(d is not None and ty(d) in {'int', 'unsigned int'} and (qual_type(d) or '').startswith('const ') and len(children(d)) == 1,
                     'unbound or nonconstant declaration', declaration=key)
                return checked(integer(children(d)[0]), ty(d))
            if k == 'PseudoObjectExpr':
                refs = {(z.get('referencedDecl', {}).get('name'), qual_type(z)) for z in walk(x) if z.get('kind') == 'DeclRefExpr'}
                names = {z.get('name') for z in walk(x) if z.get('kind') == 'MemberExpr'}
                need(len(refs) == len(names) == 1, 'ambiguous launch builtin')
                name, dtype = next(iter(refs)); axis = next(iter(names))
                need(name in launch and dtype == 'const __cuda_builtin_' + name + '_t' and axis in {'__fetch_builtin_x', '__fetch_builtin_y', '__fetch_builtin_z'}, 'unbound launch builtin')
                return launch[name]['xyz'.index(axis[-1])]
            if k == 'UnaryOperator' and x.get('opcode') == '&':
                need(len(cs) == 1 and cs[0].get('kind') == 'DeclRefExpr', 'unsupported private address')
                key = cs[0].get('referencedDecl', {}).get('id')
                need(key in local and pw(x) == len(local[key]), 'address must refer to packed private object')
                return {'ptr': True, 'space': 'private', 'slot': key, 'offset': 0, 'width': pw(x)}
            if k == 'CXXConstructExpr':
                sig = x.get('ctorType', {}).get('qualType', '')
                if t == 'float4':
                    need(sig in {'void () noexcept', 'void (const float4 &) noexcept'} and len(cs) == (0 if sig == 'void () noexcept' else 1), 'unsupported transport constructor', signature=sig)
                    return tuple([None] * 8) if not cs else value(cs[0])
                need(len(cs) == 1 and width(x) in {1, 2}, 'unsupported half constructor', signature=sig)
                if width(x) == width(cs[0]):
                    need(sig in {'void (const __half2 &)', 'void (const __half &) noexcept', 'void (const __half &)'}, 'unsupported half copy constructor', signature=sig)
                    return value(cs[0])
                need(width(x) == 1 and ty(cs[0]) == 'float' and sig == 'void (const float)', 'unsupported scalar half constructor', signature=sig)
                return cast('f16', value(cs[0]))
            if k == 'CXXMemberCallExpr':
                need(len(cs) == 1 and cs[0].get('kind') == 'MemberExpr' and cs[0].get('name') == 'operator float' and len(children(cs[0])) == 1 and width(children(cs[0])[0]) == 1 and t == 'float', 'unsupported half member conversion')
                return cast('f32', value(children(cs[0])[0]))
            if k == 'ArraySubscriptExpr' or k == 'UnaryOperator' and x.get('opcode') == '*': return load(x)
            if k == 'ConditionalOperator':
                need(len(cs) == 3 and t == 'float', 'unsupported conditional value')
                cond = value(cs[0])
                return value(cs[1] if cond else cs[2]) if type(cond) in {bool, int} else {'op': 'select', 'args': [cond, value(cs[1]), value(cs[2])]}
            if k == 'CallExpr':
                f, args = callee(x); d = callee_declaration(f); name = d['name']; sig = qual_type(d)
                if name == '__float2half2_rn':
                    need(sig == '__half2 (const float)' and t == '__half2' and len(args) == 1 and ty(args[0]) == 'float', 'unsupported broadcast signature', signature=sig)
                    v = cast('f16', value(args[0])); return (v, v)
                ops = {'__hadd2': '+', '__hmul2': '*', '__hgt2': '>', '__hlt2': '<', '__heq2': '=='}
                need(name in ops and sig == '__half2 (const __half2, const __half2)' and t == '__half2' and len(args) == 2 and all(width(a) == 2 for a in args), 'unsupported packed half intrinsic', callee=name, signature=sig)
                a, b = map(value, args); need(isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) == 2, 'intrinsic lane arity')
                op = ops[name]
                if op in {'+', '*'}: return tuple(cast('f16', binop(op, cast('f32', u), cast('f32', v))) for u, v in zip(a, b))
                return tuple(cast('f16', {'op': 'select', 'args': [binop(op, cast('f32', u), cast('f32', v)), lit(1), lit(0)]}) for u, v in zip(a, b))
            if k == 'BinaryOperator':
                op = x.get('opcode')
                need(len(cs) == 2, 'binary arity')
                a = value(cs[0])
                if op in {'&&', '||'}:
                    need(type(a) in {bool, int}, 'floating-dependent control unsupported')
                    return bool(integer(cs[1])) if (a if op == '&&' else not a) else bool(a)
                b = value(cs[1])
                if ptr(a) and op in {'+', '-'}:
                    need(type(b) is int and pw(x) == a['width'], 'unsupported pointer offset')
                    return {**a, 'offset': a['offset'] + (b if op == '+' else -b) * a['width']}
                if type(a) in {int, bool} and type(b) in {int, bool}:
                    if op in INDEX_COMPARE: return INDEX_COMPARE[op](a, b)
                    need(op in INDEX_OPERATORS or op == '/', 'unsupported integer operation', opcode=op)
                    need(op not in {'/', '%'} or a >= 0 and b > 0, 'division requires nonnegative operands')
                    need(op not in {'<<', '>>'} or a >= 0 and 0 <= b < 32, 'invalid shift')
                    return checked(a // b if op == '/' else INDEX_OPERATORS[op](a, b), t)
                need(op in {'+', '*', '-', '>', '<', '>=', '<=', '==', '!='} and all(ty(z) == 'float' for z in cs) and t in {'float', 'bool'}, 'unsupported scalar arithmetic', opcode=op, operand_types=[ty(z) for z in cs])
                return binop(op, a, b)
            need(False, 'unsupported bounded half expression', node_kind=k, dtype=t)
        def assign(dst, rhs):
            if dst.get('kind') == 'DeclRefExpr':
                key = dst.get('referencedDecl', {}).get('id')
                if key in env: env[key] = rhs; return
                if key in local:
                    need(isinstance(rhs, tuple) and len(rhs) == len(local[key]), 'private assignment width'); local[key][:] = rhs; return
            p = access(dst, True); off, w, s = p['offset'], p['width'], p['slot']
            vs = rhs if isinstance(rhs, tuple) else (rhs,)
            need(len(vs) == w and all(v is not None for v in vs), 'store lane arity or initialization')
            if p['space'] == 'private': local[s][off:off+w] = vs; return
            for i, v in enumerate(vs):
                pos = off+i
                need(s == out and pos not in writes, 'half member has multiple owners', slot=s, address=pos)
                writes[pos] = v
        def statement(x):
            budget[0] += 1; need(budget[0] <= 2000000, 'bounded interpretation budget exceeded')
            k = x.get('kind'); cs = children(x)
            if k == 'CompoundStmt':
                for z in cs: statement(z)
                return
            if k == 'DeclStmt':
                for d in cs:
                    need(d.get('kind') == 'VarDecl' and not d.get('storageClass') and len(children(d)) == 1 and (ty(d) in {'int', 'unsigned int', 'float'} or width(d) or pw(d)), 'unsupported automatic local', dtype=ty(d))
                    v = value(children(d)[0])
                    if ty(d) == 'float4':
                        need(isinstance(v, tuple) and len(v) == 8, 'transport initialization width'); local[d['id']] = list(v)
                    else: env[d['id']] = v
                return
            if k == 'IfStmt':
                need(len(cs) in {2, 3}, 'unsupported if structure')
                if integer(cs[0]): statement(cs[1])
                elif len(cs) == 3: statement(cs[2])
                return
            if k in {'ForStmt', 'WhileStmt'}:
                if k == 'ForStmt':
                    need(len(cs) == 5 and cs[1] == {}, 'unsupported for structure'); init, _, cond, step, inner = cs; statement(init)
                else:
                    need(len(cs) == 2, 'unsupported while structure'); cond, inner = cs; step = None
                count = 0
                while integer(cond):
                    count += 1; need(count <= 4096, 'loop proof bound exceeded'); statement(inner)
                    if step is not None: statement(step)
                return
            if k == 'UnaryOperator' and x.get('opcode') in {'++', '--'}:
                need(len(cs) == 1 and cs[0].get('kind') == 'DeclRefExpr' and ty(x) in {'int', 'unsigned int'}, 'unsupported induction update')
                assign(cs[0], checked(integer(cs[0]) + (1 if x['opcode'] == '++' else -1), ty(x))); return
            if k == 'CompoundAssignOperator':
                need(x.get('opcode') == '+=' and len(cs) == 2 and cs[0].get('kind') == 'DeclRefExpr', 'unsupported schedule update')
                assign(cs[0], checked(integer(cs[0]) + integer(cs[1]), ty(x))); return
            if k == 'BinaryOperator' and x.get('opcode') == '=':
                assign(cs[0], value(cs[1])); return
            if k == 'CXXOperatorCallExpr':
                f, args = callee(x); d = callee_declaration(f)
                need(d['name'] == 'operator=' and len(args) == 2 and width(args[0]) == width(args[1]) and qual_type(d) in {'__half2 &(const __half2 &)', '__half &(const __half &) noexcept', '__half &(const __half &)', 'float4 &(const float4 &) noexcept'}, 'unsupported assignment signature', signature=qual_type(d))
                assign(args[0], value(args[1])); return
            need(False, 'unsupported bounded statement', node_kind=k)
        statement(body)
    for bx in range(grid[0]):
        for lane in range(block[0]): thread(bx, lane)
    need(sorted(writes) == list(range(n)), 'half writes do not cover output exactly once', expected=n, actual=len(writes))
    def normalize(v, pos):
        need(isinstance(v, dict) and 'op' in v, 'invalid stored member expression')
        if v['op'] == 'address_read':
            s = v['slot']; addr = v['address']
            if tuple(abi[s]['shape']) == shape and addr == pos: return {'op': 'read', 'slot': s, 'axes': tuple(range(len(shape)))}
            coords = []
            for d in reversed(abi[s]['shape']): coords.append(addr % d); addr //= d
            return {'op': 'fixed_read', 'slot': s, 'coordinates': tuple(reversed(coords))}
        return {**v, **({'args': [normalize(a, pos) for a in v['args']]} if 'args' in v else {})}
    runs = []
    for pos in range(n):
        v = normalize(writes[pos], pos)
        if runs and runs[-1]['value'] == v: runs[-1]['end'] = pos+1
        else: runs.append({'end': pos+1, 'value': v})
    return {'parameters': abi, 'shape': shape, 'store': out, 'expression': {'op': 'bounded_half', 'runs': runs}}


def capture(parsed, context, registry):
    try:
        result = capture_half(parsed, context, registry)
    except LiftError as error:
        if error.kind != 'capability_missing':
            raise
        try:
            return segmented_dot_pipeline.capture(parsed, context, registry)
        except LiftError as fallback_error:
            if fallback_error.kind != 'capability_missing':
                raise
            raise error from fallback_error
    return result if result is not None else segmented_dot_pipeline.capture(parsed, context, registry)


def emit(program, context, registry):
    e = program['expression']
    if e['op'] != 'bounded_half': return segmented_dot_pipeline.emit(program, context, registry)
    from ._dsl_emit import parallel_headers, select_ranges
    shape = program['shape']; coords = ('i',) if len(shape) == 1 else ('row', 'col')
    linear = coords[0] if len(shape) == 1 else f'({coords[0]} * {shape[1]} + {coords[1]})'
    def render(x):
        op = x['op']
        if op == 'read': return f"arg{x['slot']}[{', '.join(coords[a] for a in x['axes'])}]"
        if op == 'fixed_read': return f"arg{x['slot']}[{', '.join(str(a) for a in x['coordinates'])}]"
        if op == 'literal': return f"I.f32({x['value']!r})"
        if op == 'cast': return f"I.cast({render(x['args'][0])}, I.{x['dtype']})"
        if op == 'select':
            c, a, b = map(render, x['args']); return f'({a} if {c} else {b})'
        need(op == 'binary' and len(x['args']) == 2, 'invalid proved expression')
        a, b = map(render, x['args']); return f"({a} {x['spelling']} {b})"
    directions = {'input': 'In', 'output': 'Out'}
    annotations = ', '.join(f"arg{i}: I.{directions[p['mode']]}[I.{p['dtype']}, {tuple(p['shape'])}]" for i, p in enumerate(program['parameters']))
    text = select_ranges(linear, [(r['end'], render(r['value'])) for r in e['runs']])
    out = f"arg{program['store']}"
    return '\n'.join(['import intentdsl as I', '', '@I.kernel(fast_math=False, denormal_fp_math="ieee")', f'def lifted({annotations}):', *parallel_headers(out, coords), '    ' * (len(shape)+1) + f"{out}[{', '.join(coords)}] = {text}"]) + '\n'


def register(registry):
    registry.stage('cuda.bounded_half_or_members', 'cuda_ast', 'pointwise', capture)
    registry.stage('intentdsl.bounded_half_or_emit', 'pointwise', 'intentdsl_source', emit)
