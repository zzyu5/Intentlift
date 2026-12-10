"""Finite SIMT scalarization with typed SSA, private memory and XOR collectives.

No operation-level formula recognition: control, memory and values are lowered
independently. Row reuse is checked by normalizing every output dependency over
the entire launch, never by reusing a first-block address assumption.
"""
import math
import re
from dataclasses import dataclass
from intentlift.core.errors import require
from ._dsl_emit import parallel_headers, select_ranges
from ._cuda_ast import (children, walk, qual_type, callee, callee_declaration,
                        source_spelling, INDEX_OPERATORS, INDEX_COMPARE)
from . import cooperative_records


def need(c, msg, **kw):
    require(c, msg, kind='capability_missing', **kw)


def ty(x):
    return (qual_type(x) or '').replace('__restrict', '').removeprefix('const ').strip()


@dataclass(frozen=True)
class Ref:
    id: int


@dataclass(frozen=True)
class Ptr:
    slot: object
    offset: int
    width: int
    base: str


class Graph:
    def __init__(self):
        self.nodes = []
        self.ids = {}

    def node(self, op, t, meta=(), args=()):
        key = (op, t, meta, tuple(args))
        if key not in self.ids:
            need(len(self.nodes) < 250000, 'SIMT SSA proof budget exceeded')
            self.ids[key] = len(self.nodes)
            self.nodes.append(key)
        return Ref(self.ids[key])

    def ref(self, v):
        if isinstance(v, Ref): return v
        need(type(v) in {int, bool}, 'invalid SIMT scalar value')
        return self.node('const', 'bool' if type(v) is bool else 'int', v)

    def dtype(self, v):
        return self.nodes[v.id][1] if isinstance(v, Ref) else 'bool' if type(v) is bool else 'int'

    def select(self, c, a, b):
        if type(c) in {int, bool}: return a if c else b
        need(a is not None and b is not None, 'SIMT branch reads uninitialized private value')
        if a == b: return a
        need(self.dtype(a) == self.dtype(b), 'SIMT conditional dtype mismatch')
        return self.node('select', self.dtype(a), args=(self.ref(c), self.ref(a), self.ref(b)))

    def maximum(self, a, b, t):
        if type(a) is int and type(b) is int: return max(a, b)
        need(self.dtype(a) == self.dtype(b) == t, 'SIMT maximum operand dtype mismatch')
        return self.node('max', t, args=(self.ref(a), self.ref(b)))


class Interpreter:
    def __init__(self, parsed, abi, ps):
        self.c = parsed['contract']; self.abi = abi
        self.g = Graph(); self.writes = {}; self.env = []
        self.bindings = {p['id']: i for i, p in enumerate(ps)}
        self.arrays = {}; self.steps = 0; self.cache = {}; self.branch = 0
        self.bx = 0; self.active = []

    def integer(self, v):
        need(type(v) in {int, bool}, 'SIMT address or loop control depends on input')
        return int(v)

    def checked(self, v, t):
        bits = {'int': 32, 'unsigned int': 32, 'long': 64}.get(t)
        need(bits is not None, 'unsupported SIMT integer type', dtype=t)
        if t == 'unsigned int': return int(v) % (1 << bits)
        need(-(1 << (bits-1)) <= v < (1 << (bits-1)), 'SIMT signed integer overflow', dtype=t, actual=v)
        return int(v)

    def pointer_type(self, t):
        m = re.fullmatch(r'(float|int)([24]?) \*', t)
        return (m[1], int(m[2] or 1)) if m else None

    def loc(self, x, lane):
        cs = children(x); k = x.get('kind')
        if k in {'ParenExpr', 'ImplicitCastExpr'}:
            need(len(cs) == 1 and (k == 'ParenExpr' or x.get('castKind') in {'NoOp', 'LValueToRValue'}), 'invalid SIMT lvalue wrapper')
            return self.loc(cs[0], lane)
        if k == 'DeclRefExpr':
            key = x.get('referencedDecl', {}).get('id')
            need(key in self.env[lane] and not isinstance(self.env[lane][key], Ptr), 'unbound SIMT scalar destination')
            return ('scalar', key)
        if k == 'ArraySubscriptExpr':
            p = self.val(cs[0], lane); i = self.integer(self.val(cs[1], lane))
            need(isinstance(p, Ptr), 'SIMT subscript base must be a pointer')
            p = Ptr(p.slot, p.offset + i*p.width, p.width, p.base)
        elif k == 'UnaryOperator' and x.get('opcode') == '*':
            p = self.val(cs[0], lane)
        else:
            need(False, 'unsupported SIMT lvalue', node_kind=k)
        need(isinstance(p, Ptr), 'SIMT dereference base must be a pointer')
        expected = p.base + (str(p.width) if p.width != 1 else '')
        need(ty(x) == expected, 'SIMT memory scalar type mismatch', expected=expected, actual=ty(x))
        n = math.prod(self.abi[p.slot]['shape']) if type(p.slot) is int else self.arrays[p.slot][1]
        need(p.offset >= 0 and p.offset + p.width <= n and p.offset % p.width == 0,
             'SIMT memory range or alignment violation', address=p.offset, width=p.width, extent=n)
        return ('memory', p)

    def load(self, x, lane):
        _, p = self.loc(x, lane)
        vs = []
        for off in range(p.offset, p.offset+p.width):
            if type(p.slot) is int:
                need(self.abi[p.slot]['mode'] == 'input', 'SIMT reads require immutable input view')
                v = self.g.node('read', p.base, (p.slot, off))
            else:
                v = self.env[lane].get((p.slot, off))
                need(v is not None, 'SIMT reads uninitialized private memory', address=off)
            vs.append(v)
        return tuple(vs) if p.width > 1 else vs[0]

    def store(self, x, lane, v):
        kind, p = self.loc(x, lane)
        if kind == 'scalar':
            need(self.g.dtype(v) == ty(x), 'SIMT scalar assignment dtype mismatch', expected=ty(x), actual=self.g.dtype(v))
            self.env[lane][p] = v; return
        vs = v if isinstance(v, tuple) else (v,)
        need(len(vs) == p.width, 'SIMT packed assignment lane mismatch')
        for off, z in zip(range(p.offset, p.offset+p.width), vs):
            need(self.g.dtype(z) == p.base, 'SIMT memory assignment dtype mismatch', expected=p.base, actual=self.g.dtype(z))
            if type(p.slot) is int:
                need(not self.branch and self.abi[p.slot]['mode'] == 'output', 'SIMT symbolic global store unsupported')
                key = (p.slot, off)
                need(key not in self.writes, 'SIMT output has multiple writes', slot=p.slot, address=off)
                self.writes[key] = self.g.ref(z)
            else: self.env[lane][(p.slot, off)] = z

    def val(self, x, lane):
        k = x.get('kind'); cs = children(x); t = ty(x)
        if k in {'ParenExpr', 'ConstantExpr', 'ExprWithCleanups', 'MaterializeTemporaryExpr'}:
            need(len(cs) == 1, 'SIMT wrapper arity', node_kind=k)
            return self.val(cs[0], lane)
        if k in {'ImplicitCastExpr', 'CStyleCastExpr', 'CXXStaticCastExpr'}:
            need(len(cs) == 1, 'SIMT cast arity')
            v = self.val(cs[0], lane); ck = x.get('castKind')
            if ck in {'NoOp', 'LValueToRValue'}:
                need(t == ty(cs[0]), 'SIMT non-equivalent wrapper', cast_kind=ck, source_type=ty(cs[0]), result_type=t)
                return v
            if ck == 'ArrayToPointerDecay':
                need(isinstance(v, Ptr) and self.pointer_type(t) == (v.base, v.width), 'invalid SIMT array decay')
                return v
            if ck == 'IntegralCast': return self.checked(self.integer(v), t)
            if ck == 'BitCast':
                dest = self.pointer_type(t); src = self.pointer_type(ty(cs[0]))
                need(isinstance(v, Ptr) and dest and src and dest[0] == src[0] == v.base and v.offset % dest[1] == 0,
                     'SIMT bitcast must preserve scalar element type and alignment', source_type=ty(cs[0]), result_type=t)
                return Ptr(v.slot, v.offset, dest[1], v.base)
            need(False, 'unsupported SIMT cast', cast_kind=ck, source_type=ty(cs[0]), result_type=t)
        if k == 'IntegerLiteral': return self.checked(int(x['value']), t)
        if k == 'FloatingLiteral':
            need(t == 'float', 'unsupported SIMT floating literal dtype')
            return self.g.node('const', 'float', float(x['value']))
        if k == 'DeclRefExpr':
            key = x.get('referencedDecl', {}).get('id')
            if key in self.bindings:
                s = self.bindings[key]
                return Ptr(s, 0, 1, 'float' if self.abi[s]['dtype'] == 'f32' else 'int')
            need(key in self.env[lane] and self.env[lane][key] is not None, 'SIMT uninitialized local', declaration=key)
            return self.env[lane][key]
        if k == 'PseudoObjectExpr':
            refs = {(z.get('referencedDecl', {}).get('name'), qual_type(z)) for z in walk(x) if z.get('kind') == 'DeclRefExpr'}
            members = {z.get('name') for z in walk(x) if z.get('kind') == 'MemberExpr'}
            need(len(refs) == len(members) == 1, 'ambiguous SIMT launch builtin')
            name, dt = next(iter(refs)); axis = next(iter(members))
            launch = {'threadIdx': (lane, 0, 0), 'blockIdx': (self.bx, 0, 0), 'blockDim': tuple(self.c['block']), 'gridDim': tuple(self.c['grid'])}
            need(name in launch and dt == 'const __cuda_builtin_' + name + '_t' and axis in {'__fetch_builtin_x', '__fetch_builtin_y', '__fetch_builtin_z'}, 'unbound SIMT launch builtin')
            return launch[name]['xyz'.index(axis[-1])]
        if k == 'ArraySubscriptExpr' or k == 'UnaryOperator' and x.get('opcode') == '*': return self.load(x, lane)
        if k == 'UnaryOperator':
            need(len(cs) == 1 and x.get('opcode') == '-', 'unsupported SIMT unary expression', node_kind=k)
            v = self.val(cs[0], lane)
            if type(v) is int: return self.checked(-v, t)
            need(t == 'float' and self.g.dtype(v) == 'float', 'SIMT negation dtype mismatch')
            return self.g.node('neg', t, args=(v,))
        if k == 'BinaryOperator':
            op = x.get('opcode'); need(len(cs) == 2, 'SIMT binary arity')
            a, b = (self.val(z, lane) for z in cs)
            if isinstance(a, Ptr):
                need(op in {'+', '-'} and self.pointer_type(t) == (a.base, a.width), 'unsupported SIMT pointer arithmetic')
                return Ptr(a.slot, a.offset + (1 if op == '+' else -1)*self.integer(b)*a.width, a.width, a.base)
            if type(a) in {int, bool} and type(b) in {int, bool}:
                if op in INDEX_COMPARE: return INDEX_COMPARE[op](a, b)
                if op == '/':
                    need(ty(cs[0]) == ty(cs[1]) == t and t in {'int', 'unsigned int', 'long'},
                         'SIMT integer division types', operand_types=[ty(z) for z in cs], result_type=t)
                    need(b != 0, 'SIMT integer division by zero')
                    # C++ truncates toward zero, unlike Python floor division.
                    q = abs(a) // abs(b)
                    return self.checked(-q if (a < 0) != (b < 0) else q, t)
                need(op in INDEX_OPERATORS, 'unsupported SIMT integer operation', opcode=op)
                need(op not in {'<<', '>>'} or a >= 0 and 0 <= b < 32, 'invalid SIMT shift')
                need(op != '%' or a >= 0 and b > 0, 'unsupported SIMT remainder domain')
                return self.checked(INDEX_OPERATORS[op](a, b), t)
            need(op in {'+', '-', '*', '==', '!=', '<', '>', '<=', '>='}
                 and ty(cs[0]) == ty(cs[1]) and self.g.dtype(a) == self.g.dtype(b) == ty(cs[0])
                 and ty(cs[0]) in {'float', 'int'} and t == ('bool' if op in INDEX_COMPARE else ty(cs[0])),
                 'unsupported SIMT typed arithmetic', opcode=op, operand_types=[ty(z) for z in cs])
            need(t != 'int', 'runtime SIMT integer arithmetic needs overflow proof')
            return self.g.node('binary', t, op, (self.g.ref(a), self.g.ref(b)))
        if k == 'CallExpr':
            f, args = callee(x); d = callee_declaration(f); name = d['name']; sig = qual_type(d)
            if name == '__int_as_float':
                need(sig == 'float (int)' and t == 'float' and len(args) == 1 and ty(args[0]) == 'int' and self.integer(self.val(args[0], lane)) == 0x7f800000,
                     'unsupported SIMT float bit pattern')
                return self.g.node('const', 'float', math.inf)
            if name in {'make_int2', 'make_int4', 'make_float2', 'make_float4'}:
                base = 'int' if name.startswith('make_int') else 'float'; w = int(name[-1])
                need(t == base+str(w) and len(args) == w and all(ty(z) == base for z in args)
                     and sig == t+' ('+', '.join([base]*w)+')', 'unsupported SIMT vector constructor signature', signature=sig)
                return tuple(self.val(z, lane) for z in args)
            if name == 'max':
                need(t in {'float', 'int'} and len(args) == 2 and all(ty(z) == t for z in args)
                     and sig == ('float (const float, const float)' if t == 'float' else 'int (int, int)'),
                     'unsupported SIMT maximum signature', signature=sig)
                return self.g.maximum(*(self.val(z, lane) for z in args), t)
            if name == 'run':
                spelling = source_spelling(f).decode('latin-1')
                m = re.fullmatch(r'tl::AllReduce<tl::MaxOp,(\d+),1,0,tl::NamedBarrier<(\d+)>>::run', spelling)
                need(m is not None and t in {'float', 'int'} and sig == f'{t} ({t}, {t} *)'
                     and len(args) == 2 and ty(args[0]) == t and args[1].get('kind') == 'CXXDefaultArgExpr'
                     and len(children(args[1])) == 1 and children(args[1])[0].get('castKind') == 'NullToPointer'
                     and len(children(children(args[1])[0])) == 1 and children(children(args[1])[0])[0].get('kind') == 'CXXNullPtrLiteralExpr',
                     'unsupported SIMT collective declaration or scratch argument', signature=sig, spelling=spelling)
                w, barrier = map(int, m.groups())
                need(w in {2,4,8,16,32} and barrier == self.c['block'][0] and not self.branch,
                     'unsupported SIMT collective grouping', width=w, barrier=barrier)
                key = id(x)
                if key not in self.cache:
                    active = set(self.active)
                    need(all((l ^ q) in active for l in active for q in range(w)), 'SIMT collective has incomplete active group')
                    vs = {l: self.val(args[0], l) for l in self.active}
                    delta = w//2
                    while delta:
                        vs = {l: self.g.maximum(vs[l], vs[l ^ delta], t) for l in self.active}
                        delta //= 2
                    self.cache[key] = vs
                return self.cache[key][lane]
            need(False, 'unsupported SIMT scalar call', callee=name, signature=sig)
        need(False, 'unsupported SIMT value node', node_kind=k, dtype=t)

    def statement(self, x, active):
        self.steps += len(active)
        need(self.steps <= 1000000, 'SIMT statement proof budget exceeded')
        k = x.get('kind'); cs = children(x)
        if not active: return
        self.active = active; self.cache = {}
        if k == 'CompoundStmt':
            for z in cs: self.statement(z, active)
            return
        if k == 'AttributedStmt':
            need(len(cs) == 2 and cs[0].get('kind') == 'LoopHintAttr', 'unsupported SIMT statement attribute')
            self.statement(cs[1], active); return
        if k == 'ExprWithCleanups':
            need(len(cs) == 1, 'invalid SIMT statement wrapper'); self.statement(cs[0], active); return
        if k == 'DeclStmt':
            for d in cs:
                t = ty(d); init = children(d)
                need(d.get('kind') == 'VarDecl' and not d.get('storageClass'), 'unsupported SIMT declaration')
                m = re.fullmatch(r'(float|int)\[(\d+)\]', t)
                if m:
                    base, n = m[1], int(m[2]); need(0 < n <= 1024 and not init, 'unsupported SIMT private array initialization')
                    self.arrays[d['id']] = (base, n)
                    for l in active:
                        self.env[l][d['id']] = Ptr(d['id'], 0, 1, base)
                        for off in range(n): self.env[l][(d['id'], off)] = None
                else:
                    need(t in {'int', 'unsigned int', 'float'} and len(init) <= 1, 'unsupported SIMT scalar local', dtype=t)
                    for l in active: self.env[l][d['id']] = self.val(init[0], l) if init else None
            return
        if k == 'ForStmt':
            need(len(cs) == 5 and cs[1] == {} and cs[0].get('kind') == 'DeclStmt' and cs[2].get('kind') == 'BinaryOperator'
                 and cs[3].get('kind') == 'UnaryOperator' and cs[3].get('opcode') == '++', 'unsupported SIMT for structure')
            self.statement(cs[0], active)
            for count in range(1025):
                live = [l for l in active if self.integer(self.val(cs[2], l))]
                if not live: return
                need(count < 1024, 'SIMT loop bound exceeds proof budget')
                self.statement(cs[4], live)
                self.statement(cs[3], live)
            return
        if k == 'UnaryOperator' and x.get('opcode') == '++':
            need(len(cs) == 1 and ty(cs[0]) in {'int', 'unsigned int'}, 'unsupported SIMT increment')
            for l in active: self.store(cs[0], l, self.checked(self.integer(self.val(cs[0], l))+1, ty(cs[0])))
            return
        if k == 'IfStmt':
            need(len(cs) in {2,3}, 'unsupported SIMT conditional structure')
            conditions = {l: self.val(cs[0], l) for l in active}
            yes = [l for l in active if type(conditions[l]) in {int,bool} and conditions[l]]
            no = [l for l in active if type(conditions[l]) in {int,bool} and not conditions[l]]
            self.statement(cs[1], yes)
            if len(cs) == 3: self.statement(cs[2], no)
            for l in active:
                c = conditions[l]
                if type(c) in {int,bool}: continue
                original = self.env[l].copy(); self.branch += 1
                self.statement(cs[1], [l]); a = self.env[l].copy()
                self.env[l] = original.copy()
                if len(cs) == 3: self.statement(cs[2], [l])
                b = self.env[l].copy(); self.branch -= 1
                need(a.keys() == b.keys(), 'SIMT symbolic branches declare different locals')
                merged = {}
                for key in a:
                    if a[key] == b[key]: merged[key] = a[key]
                    else:
                        need(not isinstance(a[key], Ptr) and not isinstance(b[key], Ptr), 'SIMT branch changes pointer')
                        merged[key] = self.g.select(c, a[key], b[key])
                self.env[l] = merged
            return
        if k == 'BinaryOperator' and x.get('opcode') == '=':
            need(len(cs) == 2, 'SIMT assignment arity')
            vals = {l: self.val(cs[1], l) for l in active}
            for l in active: self.store(cs[0], l, vals[l])
            return
        if k == 'CXXOperatorCallExpr':
            f, args = callee(x); d = callee_declaration(f)
            t = ty(args[0]) if args else ''
            need(d['name'] == 'operator=' and len(args) == 2 and t in {'float2','float4','int2','int4'} and ty(args[1]) == t
                 and qual_type(d) in {f'{t} &(const {t} &) noexcept', f'{t} &({t} &&) noexcept'}, 'unsupported SIMT vector assignment', signature=qual_type(d))
            vals = {l: self.val(args[1], l) for l in active}
            for l in active: self.store(args[0], l, vals[l])
            return
        need(False, 'unsupported SIMT statement', node_kind=k)


def capture_simt(parsed):
    c = parsed['contract']; abi = c['parameters']; fn = parsed['function']
    ps = [z for z in children(fn) if z.get('kind') == 'ParmVarDecl']
    if not abi or len(ps) != len(abi): return None
    for p, a in zip(ps, abi):
        base = {'f32':'float', 'i32':'int'}.get(a['dtype'])
        if (base is None or ty(p) != base+' *' or a['mode'] not in {'input','output'}
                or a['name'] != p.get('name') or len(a['shape']) != 2
                or any(type(d) is not int or d <= 0 for d in a['shape'])
                or a['mode'] == 'output' and (qual_type(p) or '').startswith('const ')): return None
    outs = [i for i,a in enumerate(abi) if a['mode'] == 'output']
    if not outs or not any(a['mode'] == 'input' for a in abi): return None
    if len({tuple(abi[i]['shape']) for i in outs}) != 1: return None
    body = next((z for z in children(fn) if z.get('kind') == 'CompoundStmt'), None)
    if body is None or not any(z.get('kind') == 'CallExpr' and any(q.get('referencedDecl',{}).get('name') == 'run' for q in children(children(z)[0])) for z in walk(body)): return None
    need(c['shared_mem'] == 0 and c['grid'][1:] == [1,1] and c['block'][1:] == [1,1]
         and all(type(d) is int and d > 0 for d in c['grid']+c['block']) and c['block'][0] <= 1024
         and c['grid'][0]*c['block'][0] <= 4096, 'SIMT launch outside bounded scalarization domain')
    it = Interpreter(parsed, abi, ps)
    for bx in range(c['grid'][0]):
        it.bx = bx; it.env = [{} for _ in range(c['block'][0])]
        it.statement(body, list(range(c['block'][0])))
    for s in outs:
        n = math.prod(abi[s]['shape'])
        need(sorted(off for slot,off in it.writes if slot == s) == list(range(n)),
             'SIMT output coverage is not exact', slot=s, expected=n,
             actual=sum(slot == s for slot,off in it.writes))
    # Every dependency in every row is checked. Reads use row coordinates only
    # when the concrete address belongs to that row of that input view.
    graph = Graph(); memo = {}
    def normalize(ref, row):
        key = (ref.id, row)
        if key in memo: return memo[key]
        op,t,meta,args = it.g.nodes[ref.id]
        if op == 'read':
            s,off = meta; shape = abi[s]['shape']
            if shape[0] == abi[outs[0]]['shape'][0] and off//shape[1] == row:
                op,meta = 'row_read',(s,off%shape[1])
            else: op,meta = 'fixed_read',(s,off//shape[1],off%shape[1])
        result = graph.node(op,t,meta,tuple(normalize(a,row) for a in args)); memo[key] = result
        return result
    rows, cols = abi[outs[0]]['shape']; stores = {}
    for s in outs:
        first = None
        for row in range(rows):
            values = tuple(normalize(it.writes[s,row*cols+col], row) for col in range(cols))
            if first is None: first = values
            need(values == first, 'SIMT row dependency mapping is not uniform', slot=s, row=row)
        stores[s] = first
    return {'parameters':abi, 'shape':tuple(abi[outs[0]]['shape']), 'store':outs[0],
            'expression':{'op':'simt_ssa', 'nodes':graph.nodes, 'stores':stores}}


def capture(parsed, context, registry):
    result = capture_simt(parsed)
    return result if result is not None else cooperative_records.dispatch(parsed, context, registry)


def emit(program, context, registry):
    e = program['expression']
    if e['op'] != 'simt_ssa': return cooperative_records.dispatch_emit(program, context, registry)
    abi = program['parameters']; nodes = e['nodes']; stores = e['stores']
    live = set()
    def visit(r):
        if r.id in live: return
        live.add(r.id)
        for a in nodes[r.id][3]: visit(a)
    for values in stores.values():
        for r in values: visit(r)
    dirs = {'input':'In','output':'Out'}
    anns = ', '.join(f"arg{s}: I.{dirs[a['mode']]}[I.{a['dtype']}, {tuple(a['shape'])}]" for s,a in enumerate(abi))
    lines = ['import intentdsl as I', '', '@I.kernel(fast_math=False, denormal_fp_math="ieee")', f'def lifted({anns}):',
             *parallel_headers(f"arg{program['store']}", ('row',))]
    def name(r): return f'v{r.id}'
    for i,(op,t,meta,args) in enumerate(nodes):
        if i not in live: continue
        ns = [name(a) for a in args]
        if op == 'const':
            if t == 'float':
                text = ('I.inf' if meta > 0 else '-I.inf') if math.isinf(meta) else f'I.f32({meta!r})'
            elif t == 'int': text = f'I.i32({meta})'
            else: text = 'True' if meta else 'False'
        elif op == 'row_read': text = f'arg{meta[0]}[row, {meta[1]}]'
        elif op == 'fixed_read': text = f'arg{meta[0]}[{meta[1]}, {meta[2]}]'
        elif op == 'select': text = f'({ns[1]} if {ns[0]} else {ns[2]})'
        elif op == 'max':
            text = f'I.maximum_num({ns[0]}, {ns[1]})' if t == 'float' else f'({ns[0]} if {ns[0]} > {ns[1]} else {ns[1]})'
        elif op == 'neg': text = f'(-{ns[0]})'
        elif op == 'binary': text = f'({ns[0]} {meta} {ns[1]})'
        else: need(False, 'invalid SIMT SSA operation', op=op)
        lines.append(f'        v{i} = {text}')
    lines.append(f"        for col in I.parallel(arg{program['store']}.dim(1)):")
    for s,values in stores.items():
        text = select_ranges('col', ((col + 1, name(value)) for col, value in enumerate(values)))
        lines.append(f'            arg{s}[row, col] = {text}')
    return '\n'.join(lines)+'\n'


def register(registry):
    registry.stage('cuda.simt_members', 'cuda_ast', 'pointwise', capture)
    registry.stage('intentdsl.simt_members', 'pointwise', 'intentdsl_source', emit)
