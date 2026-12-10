"""Compose bounded scalar SIMT execution, aggregate values and SDK collectives.

No operator formula is recognized: all scalar arithmetic comes from the AST.
The bounded executor proves concrete addresses before row-coordinate factoring.
"""
import copy
import itertools
import math
import operator
import re
from . import cooperative_literals, cooperative_members
from ._cuda_ast import children, walk, qual_type, callee, callee_declaration, source_spelling
from intentlift.core.errors import require
from ._dsl_emit import parallel_headers, select_ranges


def need(ok, message, **details):
    require(ok, message, kind='capability_missing', **details)


def body(fn):
    return next((n for n in children(fn) if n.get('kind') == 'CompoundStmt'), None)


def dtype(n):
    return n.get('type', {}).get('desugaredQualType', qual_type(n))


class Executor:
    def __init__(self, parsed):
        self.p = parsed
        self.c = parsed['contract']
        self.abi = self.c['parameters']
        self.functions = parsed.get('device_functions', {})
        records = parsed.get('records', {})
        if isinstance(records, dict): records = records.values()
        self.records = {r['name']: r for r in records if r.get('name') and any(x.get('kind') == 'FieldDecl' for x in children(r))}
        self.nodes = []
        self.intern = {}
        self.writes = {}
        self.reads = []
        self.depth = 0
        self.steps = 0

    def node(self, op, *args):
        key = (op,) + args
        if key not in self.intern:
            need(len(self.nodes) < 200000, 'scalar collective DAG limit')
            self.intern[key] = len(self.nodes)
            self.nodes.append(key)
        return ('v', self.intern[key])

    def fields(self, ty):
        ty = ty.removeprefix('const ')
        need(ty in self.records, 'unsupported aggregate type', dtype=ty)
        r = self.records[ty]
        fs = [f for f in children(r) if f.get('kind') == 'FieldDecl']
        need(fs and all(qual_type(f) == 'float' and not f.get('isBitfield') for f in fs)
             and not r.get('bases') and not any(x.get('kind') == 'CXXMethodDecl' and x.get('virtual') for x in children(r)), 'aggregate must have plain f32 fields', dtype=ty)
        return fs

    def select(self, c, a, b):
        if type(c) == bool: return copy.deepcopy(a if c else b)
        if isinstance(a, dict):
            need(isinstance(b, dict) and a.keys() == b.keys(), 'aggregate conditional type mismatch')
            return {k: self.select(c, a[k], b[k]) for k in a}
        need(a is not None and b is not None, 'uninitialized conditional member')
        return self.node('select', c, a, b)

    def peel(self, n):
        while n.get('kind') in {'ExprWithCleanups', 'ParenExpr', 'MaterializeTemporaryExpr', 'CXXBindTemporaryExpr', 'ConstantExpr'}:
            need(len(children(n)) == 1, 'unexpected scalar wrapper', node_kind=n.get('kind'))
            n = children(n)[0]
        return n

    def direct(self, n):
        ref, args = callee(n)
        return ref, callee_declaration(ref), args

    def member_call(self, n, e):
        f = children(n)[0]
        if f.get('kind') == 'ImplicitCastExpr': f = children(f)[0]
        need(f.get('kind') == 'MemberExpr' and len(children(f)) == 1 and len(children(n)) == 1,
             'unsupported member call', node_kind=n.get('kind'))
        obj = self.expr(children(f)[0], e)
        need(isinstance(obj, tuple) and obj[0] == 'group', 'SDK receiver must be bound group')
        name = f.get('name'); width = obj[1]
        if name == 'operator thread_block_tile':
            need('thread_block_tile<32' in dtype(n) and width == 32, 'unsupported group conversion')
            return obj
        need(qual_type(n) == 'unsigned int' and name in {'size', 'thread_rank', 'meta_group_rank', 'meta_group_size'}, 'unsupported group method', method=name)
        return {'size': width, 'thread_rank': e['_tid'] % width,
                'meta_group_rank': e['_tid'] // width,
                'meta_group_size': self.c['block'][0] // width}[name]

    def address(self, n, e):
        n = self.peel(n)
        need(n.get('kind') == 'ArraySubscriptExpr' and len(children(n)) == 2, 'expected scalar memory access')
        p = self.expr(children(n)[0], e); i = self.expr(children(n)[1], e)
        need(isinstance(p, tuple) and p[0] == 'ptr' and type(i) == int, 'nonconcrete scalar address')
        slot, pos = p[1], p[2] + i
        need(0 <= pos < math.prod(self.abi[slot]['shape']), 'scalar access outside ABI', slot=slot, index=pos)
        return slot, pos

    def assign(self, lhs, value, e):
        lhs = self.peel(lhs); k = lhs.get('kind')
        if k == 'DeclRefExpr':
            key = lhs['referencedDecl']['id']; need(key in e, 'assignment to unbound local')
            e[key] = copy.deepcopy(value); return
        if k == 'MemberExpr':
            need(not lhs.get('isArrow') and len(children(lhs)) == 1, 'unsupported record lvalue')
            obj = self.expr(children(lhs)[0], e); key = lhs['referencedMemberDecl']
            need(isinstance(obj, dict) and key in obj, 'unbound record field')
            obj[key] = value; return
        slot, pos = self.address(lhs, e)
        need(self.abi[slot]['mode'] == 'output' and (slot, pos) not in self.writes and value is not None,
             'write must uniquely target output', slot=slot, index=pos)
        self.writes[slot, pos] = value

    def function(self, key, args, parent):
        need(key in self.functions and self.depth < 16, 'missing or recursive device function')
        fn = self.functions[key]
        ps = [x for x in children(fn) if x.get('kind') == 'ParmVarDecl']
        need(len(ps) == len(args) and all(qual_type(p) in self.records or qual_type(p) in {'float', 'bool'} for p in ps), 'device function must take scalar or aggregate values')
        env = {'_tid': parent['_tid'], '_block': parent['_block']}
        env.update({p['id']: copy.deepcopy(v) for p, v in zip(ps, args)})
        self.depth += 1
        try:
            self.stmt(body(fn), env)
            need('_return' in env, 'device function must return a value')
            return env['_return']
        finally: self.depth -= 1

    def expr(self, n, e):
        n = self.peel(n); k = n.get('kind'); ty = qual_type(n); cs = children(n)
        if k in {'ImplicitCastExpr', 'CXXStaticCastExpr'}:
            need(len(cs) == 1, 'unsupported cast operands', node_kind=k)
            ck = n.get('castKind')
            if ck in {'LValueToRValue', 'NoOp'}: return self.expr(cs[0], e)
            if ck == 'IntegralCast':
                v = self.expr(cs[0], e)
                need(type(v) == int and ty in {'int', 'unsigned int'}, 'nonintegral schedule cast')
                if ty == 'unsigned int': return v % (1 << 32)
                need(-(1 << 31) <= v < (1 << 31), 'schedule cast overflow'); return v
            if ck in {'UserDefinedConversion', 'UncheckedDerivedToBase'}:
                v = self.expr(cs[0], e)
                need(isinstance(v, tuple) and v[0] == 'group' and 'cooperative_groups::' in dtype(n), 'unsupported non-group conversion', cast_kind=ck)
                return v
            need(False, 'unsupported scalar conversion', node_kind=k, cast_kind=ck, operand_types=[qual_type(x) for x in cs])
        if k == 'IntegerLiteral': return int(n['value'])
        if k == 'FloatingLiteral':
            need(ty == 'float', 'only f32 literals supported'); return self.node('literal', float(n['value']))
        if k == 'DeclRefExpr':
            ref = n['referencedDecl']; key = ref['id']
            if ref.get('kind') == 'FunctionDecl': return ('fn', key)
            need(key in e, 'unbound scalar declaration', declaration=ref.get('name'))
            return e[key]
        if k == 'PseudoObjectExpr':
            refs = {(x.get('referencedDecl', {}).get('name'), qual_type(x)) for x in walk(n) if x.get('kind') == 'DeclRefExpr'}
            ms = {x.get('name') for x in walk(n) if x.get('kind') == 'MemberExpr'}
            need(len(refs) == len(ms) == 1, 'unsupported launch coordinate')
            name, rty = next(iter(refs)); axis = next(iter(ms))
            need(name in {'blockIdx', 'threadIdx'} and rty == 'const __cuda_builtin_' + name + '_t' and axis in {'__fetch_builtin_x', '__fetch_builtin_y', '__fetch_builtin_z'}, 'unknown launch builtin')
            return (e['_block'] if name == 'blockIdx' else (e['_tid'], 0, 0))['xyz'.index(axis[-1])]
        if k in {'CXXMemberCallExpr', 'CallExpr'} and cs:
            f = cs[0]
            if f.get('kind') == 'ImplicitCastExpr' and children(f): f = children(f)[0]
            if f.get('kind') == 'MemberExpr': return self.member_call(n, e)
        if k in {'CallExpr', 'CXXOperatorCallExpr'}:
            ref, decl, args = self.direct(n); name = decl['name']; sig = qual_type(decl)
            if name == 'operator=' and decl['id'] in self.functions:
                need(len(args) == 2 and qual_type(args[0]) in self.records and qual_type(args[0]) == qual_type(args[1]), 'unsupported aggregate assignment')
                fn = self.functions[decl['id']]
                need(fn.get('isImplicit') and qual_type(args[0]) + ' &(' in sig, 'only implicit aggregate assignment supported')
                v = copy.deepcopy(self.expr(args[1], e)); self.assign(args[0], v, e); return v
            if decl['id'] in self.functions:
                return self.function(decl['id'], [self.expr(a, e) for a in args], e)
            if name == '__builtin_inff':
                need(not args and ty == 'float' and sig in {'float () noexcept', 'float ()'}, 'invalid infinity builtin')
                return self.node('literal', math.inf)
            if name in {'expf', 'exp2f', 'log2f'}:
                need(sig == 'float (float)' and len(args) == 1 and qual_type(args[0]) == 'float', 'invalid scalar math signature')
                return self.node({'expf': 'exp', 'exp2f': 'exp2', 'log2f': 'log2'}[name], self.expr(args[0], e))
            if name == 'this_thread_block':
                need(not args and source_spelling(ref) in {b'cg::this_thread_block', b'cooperative_groups::this_thread_block'} and 'cooperative_groups::' in dtype(n), 'invalid block group call')
                return ('group', self.c['block'][0])
            if name == 'tiled_partition':
                spell = source_spelling(ref).decode('latin1')
                m = re.fullmatch(r'(?:cg|cooperative_groups)::tiled_partition<(\d+)>', spell)
                need(m and int(m[1]) == 32 and len(args) == 1 and self.expr(args[0], e) == ('group', self.c['block'][0]) and 'const cooperative_groups::' in sig and 'thread_block &' in sig, 'unsupported tiled partition')
                need(self.c['block'][0] % 32 == 0, 'partial warp partition')
                return ('group', 32)
            need(False, 'unsupported scalar SDK call', callee=name, signature=sig)
        if k == 'CXXConstructExpr':
            fs = self.fields(ty); r = self.records[ty]
            sig = n.get('ctorType', {}).get('qualType')
            ctor = [x for x in children(r) if x.get('kind') == 'CXXConstructorDecl' and qual_type(x) == sig]
            need(len(ctor) == 1 and ctor[0].get('isImplicit'), 'record construction must be implicit', signature=sig)
            if not cs:
                need(sig == 'void () noexcept' and not children(body(ctor[0])), 'default record constructor has effects')
                return {f['id']: None for f in fs}
            need(len(cs) == 1 and sig in {'void (const ' + ty + ' &) noexcept', 'void (' + ty + ' &&) noexcept'}, 'unsupported record constructor', signature=sig)
            v = self.expr(cs[0], e)
            need(isinstance(v, dict) and set(v) == {f['id'] for f in fs}, 'record copy type mismatch')
            return copy.deepcopy(v)
        if k == 'InitListExpr':
            fs = self.fields(ty); need(len(fs) == len(cs), 'aggregate initializer arity')
            return {f['id']: self.expr(v, e) for f, v in zip(fs, cs)}
        if k == 'MemberExpr':
            need(not n.get('isArrow') and len(cs) == 1, 'unsupported member expression')
            obj = self.expr(cs[0], e); key = n['referencedMemberDecl']
            need(isinstance(obj, dict) and key in obj, 'record member declaration mismatch')
            return obj[key]
        if k == 'ArraySubscriptExpr':
            slot, pos = self.address(n, e)
            need(self.abi[slot]['mode'] == 'input' and ty in {'float', 'const float'}, 'unsupported global read', slot=slot)
            self.reads.append((slot, pos))
            return self.node('read', slot, pos)
        if k == 'ConditionalOperator':
            need(len(cs) == 3, 'conditional arity')
            c = self.expr(cs[0], e)
            if type(c) == bool: return self.expr(cs[1] if c else cs[2], e)
            return self.select(c, self.expr(cs[1], e), self.expr(cs[2], e))
        if k == 'UnaryOperator' and n.get('opcode') == '-':
            v = self.expr(cs[0], e)
            need(ty == 'float' and v is not None, 'unsupported scalar negation')
            return self.node('neg', v)
        if k == 'BinaryOperator':
            op = n.get('opcode')
            if op == '=':
                v = copy.deepcopy(self.expr(cs[1], e)); self.assign(cs[0], v, e); return v
            a, b = [self.expr(x, e) for x in cs]
            need(a is not None and b is not None, 'uninitialized scalar operand')
            if isinstance(a, tuple) and a[0] == 'ptr':
                need(op == '+' and type(b) == int, 'unsupported pointer operation'); return ('ptr', a[1], a[2] + b)
            ops = {'+': operator.add, '-': operator.sub, '*': operator.mul, '/': operator.floordiv, '%': operator.mod,
                   '>': operator.gt, '<': operator.lt, '>=': operator.ge, '<=': operator.le, '==': operator.eq, '!=': operator.ne}
            need(op in ops, 'unsupported scalar binary', opcode=op)
            if type(a) == type(b) == int:
                need(op not in {'/', '%'} or a >= 0 and b > 0, 'undefined integer division')
                v = ops[op](a, b)
                if ty == 'unsigned int': v %= 1 << 32
                elif ty == 'int': need(-(1 << 31) <= v < (1 << 31), 'signed schedule overflow')
                return v
            need(ty in {'float', 'bool'} and all(qual_type(x) == 'float' for x in cs) and op != '%', 'unsupported mixed scalar arithmetic', operand_types=[qual_type(x) for x in cs])
            return self.node(op, a, b)
        need(False, 'unsupported scalar value', node_kind=k, dtype=ty)

    def stmt(self, n, e):
        self.steps += 1; need(self.steps <= 2000000, 'bounded scalar execution limit')
        if '_return' in e: return
        n = self.peel(n); k = n.get('kind'); cs = children(n)
        if k == 'CompoundStmt':
            for s in cs: self.stmt(s, e)
        elif k == 'DeclStmt':
            for d in cs:
                if d.get('kind') == 'NamespaceAliasDecl': continue
                need(d.get('kind') == 'VarDecl' and not d.get('storageClass') and not d.get('tls'), 'unsupported local declaration')
                xs = children(d)
                if xs: need(len(xs) == 1, 'unexpected local initializer')
                if xs: v = self.expr(xs[0], e)
                elif qual_type(d) in self.records: v = {f['id']: None for f in self.fields(qual_type(d))}
                else: v = None
                e[d['id']] = copy.deepcopy(v)
        elif k == 'IfStmt':
            need(len(cs) in {2, 3}, 'unsupported if structure')
            c = self.expr(cs[0], e); need(type(c) == bool, 'data-dependent statement branch unsupported')
            if c: self.stmt(cs[1], e)
            elif len(cs) == 3: self.stmt(cs[2], e)
        elif k == 'ReturnStmt':
            e['_return'] = copy.deepcopy(self.expr(cs[0], e)) if cs else None
        elif k == 'ForStmt':
            need(len(cs) == 5 and cs[1] == {}, 'unsupported loop structure')
            self.stmt(cs[0], e)
            for iteration in range(4097):
                c = self.expr(cs[2], e); need(type(c) == bool, 'nonconcrete loop domain')
                if not c or '_return' in e: break
                need(iteration < 4096, 'bounded scalar loop exceeded')
                self.stmt(cs[4], e); self.stmt(cs[3], e)
        elif k == 'CompoundAssignOperator':
            need(n.get('opcode') == '+=' and qual_type(n) == 'int', 'unsupported loop increment')
            a, b = [self.expr(x, e) for x in cs]
            need(type(a) == type(b) == int and -(1 << 31) <= a + b < (1 << 31), 'invalid integer update')
            self.assign(cs[0], a + b, e)
        else: self.expr(n, e)

    def collective(self, n, envs):
        ref, decl, args = self.direct(n)
        need(decl['name'] == 'reduce' and source_spelling(ref) in {b'cg::reduce', b'cooperative_groups::reduce'} and len(args) == 3, 'unsupported collective')
        need('const cooperative_groups::__v1::thread_block_tile<32> &' in qual_type(decl), 'collective requires complete warp tile')
        vals = {}; keys = {}
        for tid, e in envs.items():
            need(self.expr(args[0], e) == ('group', 32), 'collective group mismatch')
            f = self.expr(args[2], e); need(isinstance(f, tuple) and f[0] == 'fn', 'collective requires bound function value')
            keys[tid] = f[1]; vals[tid] = copy.deepcopy(self.expr(args[1], e))
        for base in sorted({t // 32 * 32 for t in envs}):
            lanes = range(base, base + 32)
            need(all(t in vals for t in lanes) and len({keys[t] for t in lanes}) == 1, 'divergent collective participation')
            key = keys[base]
            fn = self.functions.get(key); need(fn is not None, 'collective function body unavailable')
            ps = [p for p in children(fn) if p.get('kind') == 'ParmVarDecl']
            need(len(ps) == 2 and qual_type(ps[0]) == qual_type(ps[1]) and qual_type(ps[0]) in self.records and all(isinstance(vals[t], dict) for t in lanes), 'collective scalar/record signature mismatch')
            offset = 16
            while offset:
                old = {t: vals[t] for t in lanes}
                for t in lanes: vals[t] = self.function(key, [old[t], old[base + ((t-base) ^ offset)]], envs[t])
                offset //= 2
        return vals

    def run(self):
        ps = [p for p in children(self.p['function']) if p.get('kind') == 'ParmVarDecl']
        for bc in itertools.product(*(range(x) for x in self.c['grid'])):
            envs = {t: {'_tid': t, '_block': bc, **{p['id']: ('ptr', i, 0) for i, p in enumerate(ps)}} for t in range(self.c['block'][0])}
            for s in children(body(self.p['function'])):
                active = {t: e for t, e in envs.items() if '_return' not in e}
                if not active: break
                # Collective declarations are evaluated simultaneously, not lane by lane.
                d = children(s)[0] if s.get('kind') == 'DeclStmt' and len(children(s)) == 1 else None
                x = self.peel(children(d)[0]) if d and d.get('kind') == 'VarDecl' and len(children(d)) == 1 else None
                is_reduce = False
                if x and x.get('kind') == 'CallExpr':
                    f = children(x)[0]
                    if f.get('kind') == 'ImplicitCastExpr' and children(f) and children(f)[0].get('kind') == 'DeclRefExpr':
                        is_reduce = children(f)[0].get('referencedDecl', {}).get('name') == 'reduce'
                if is_reduce:
                    vs = self.collective(x, active)
                    for t, e in active.items(): e[d['id']] = vs[t]
                else:
                    for e in active.values(): self.stmt(s, e)


def capture(parsed, context, registry):
    abi = parsed['contract']['parameters']; fn = parsed['function']
    ps = [p for p in children(fn) if p.get('kind') == 'ParmVarDecl']
    # Check ABI before touching any positional slots or control-flow children.
    if len(ps) != len(abi) or not abi or any(a['dtype'] != 'f32' or a['mode'] not in {'input', 'output'} or len(a['shape']) != 2 for a in abi): return None
    if sum(a['mode'] == 'output' for a in abi) != 1 or not any(a['mode'] == 'input' for a in abi): return None
    if any(qual_type(p).replace('__restrict', '').strip() != ('const float *' if a['mode'] == 'input' else 'float *') for p, a in zip(ps, abi)): return None
    if not any(n.get('kind') == 'DeclRefExpr' and n.get('referencedDecl', {}).get('name') == 'reduce' for n in walk(fn)): return None
    c = parsed['contract']; grid = c['grid']; block = c['block']
    need(len(grid) == len(block) == 3 and block[1:] == [1, 1] and all(type(x) == int and x > 0 for x in grid + block) and math.prod(grid) * math.prod(block) <= 8192 and block[0] <= 1024 and c['shared_mem'] == 0, 'collective launch outside bounded proof')
    out = next(i for i, a in enumerate(abi) if a['mode'] == 'output'); shape = abi[out]['shape']
    need(all(a['shape'] == shape for a in abi) and math.prod(shape) <= 8192, 'row factoring requires equal bounded view shapes')
    ex = Executor(parsed); ex.run()
    expected = {(out, i) for i in range(math.prod(shape))}
    need(set(ex.writes) == expected, 'complete launch does not write output exactly once', expected=len(expected), actual=len(ex.writes))
    # Rebuild a hash-consed DAG after proving each read's row relative to each
    # output. This compares actual expressions for every row, not just addresses.
    normalized = []; intern = {}; memo = {}
    def norm(v, row):
        need(isinstance(v, tuple) and v[0] == 'v', 'output contains nonscalar value')
        key = (v[1], row)
        if key in memo: return memo[key]
        node = ex.nodes[v[1]]; op = node[0]
        if op == 'read':
            slot, pos = node[1:]
            need(pos // shape[1] == row, 'global read cannot be mapped to current output row', slot=slot, index=pos, row=row)
            result = ('read', slot, pos % shape[1])
        elif op == 'literal': result = node
        else: result = (op,) + tuple(norm(x, row) for x in node[1:])
        if result not in intern:
            intern[result] = len(normalized); normalized.append(result)
        value = ('v', intern[result]); memo[key] = value; return value
    roots = []
    for row in range(shape[0]):
        current = [norm(ex.writes[out, row * shape[1] + col], row) for col in range(shape[1])]
        if row == 0: roots = current
        else: need(current == roots, 'lane value mapping differs across launch rows', row=row)
    return {'parameters': abi, 'shape': tuple(shape), 'store': out,
            'expression': {'op': 'cooperative_record_members', 'nodes': normalized, 'roots': roots}}


def emit(program):
    abi = program['parameters']; e = program['expression']; out = 'arg' + str(program['store'])
    params = ', '.join(f"arg{i}: I.{('In' if a['mode']=='input' else 'Out')}[I.f32, {tuple(a['shape'])}]" for i, a in enumerate(abi))
    lines = ['import intentdsl as I', '', '@I.kernel(fast_math=False, denormal_fp_math="ieee")', f'def lifted({params}):', *parallel_headers(out, ('row', 'col'))]
    def ref(v): return 'v' + str(v[1])
    for i, node in enumerate(e['nodes']):
        op, *xs = node
        if op == 'literal':
            x = xs[0]; text = ('I.inf' if x > 0 else '-I.inf') if math.isinf(x) else f'I.f32({x!r})'
        elif op == 'read': text = f'arg{xs[0]}[row, {xs[1]}]'
        elif op == 'select': text = f'({ref(xs[1])} if {ref(xs[0])} else {ref(xs[2])})'
        elif op == 'neg': text = '-' + ref(xs[0])
        elif op in {'exp', 'exp2', 'log2'}: text = f'I.{op}({ref(xs[0])})'
        else: text = f'({ref(xs[0])} {op} {ref(xs[1])})'
        lines.append(f'            v{i} = {text}')
    text = select_ranges('col', ((col + 1, ref(value)) for col, value in enumerate(e['roots'])))
    lines.append(f'            {out}[row, col] = {text}')
    return '\n'.join(lines) + '\n'


def dispatch(parsed, context, registry):
    candidate = capture(parsed, context, registry)
    return candidate if candidate is not None else cooperative_literals.capture(parsed, context, registry)


def dispatch_emit(program, context, registry):
    if program['expression']['op'] == 'cooperative_record_members': return emit(program)
    return cooperative_members.emit(program, context, registry)


def register(registry):
    registry.stage('cuda.cooperative_records_or_members', 'cuda_ast', 'pointwise', dispatch)
    registry.stage('intentdsl.cooperative_records_or_members', 'pointwise', 'intentdsl_source', dispatch_emit)
