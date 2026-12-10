"""Bounded static address interpretation and fully checked member routing."""
import math
from ._dsl_emit import parallel_headers, select_ranges
from ._cuda_ast import children, walk, callee
from .simt_members import Interpreter, Ptr, ty, need
from . import bounded_f32
from intentlift.core.errors import LiftError


class MemoryInterpreter(Interpreter):
    def __init__(self, parsed, abi, ps):
        super().__init__(parsed, abi, ps)
        self.functions = parsed.get('device_functions', {})
        self.dead = set()

    def loc(self, x, lane):
        if x.get('kind') == 'DeclRefExpr':
            key = x.get('referencedDecl', {}).get('id')
            if key in self.env[lane] and self.pointer_type(ty(x)):
                return ('pointer', key)
        return super().loc(x, lane)

    def store(self, x, lane, v):
        kind, key = self.loc(x, lane)
        if kind == 'pointer':
            need(isinstance(v, Ptr) and self.pointer_type(ty(x)) == (v.base, v.width),
                 'static pointer assignment changes element type', actual=ty(x))
            self.env[lane][key] = v
            return
        super().store(x, lane, v)

    def val(self, x, lane):
        if x.get('kind') == 'BinaryOperator' and x.get('opcode') == '/':
            cs = children(x)
            need(len(cs) == 2 and ty(x) in {'int','unsigned int'} and all(ty(z) == ty(x) for z in cs),
                 'static division requires matching integer types', operand_types=[ty(z) for z in cs])
            a,b = (self.integer(self.val(z,lane)) for z in cs)
            need(b != 0 and not (ty(x) == 'int' and a == -(1 << 31) and b == -1),
                 'undefined static integer division', numerator=a, denominator=b)
            q = abs(a)//abs(b)
            return self.checked(-q if (a < 0) != (b < 0) else q,ty(x))
        if x.get('kind') == 'CallExpr':
            ref, args = callee(x)
            key = ref.get('referencedDecl', {}).get('id')
            if key in self.functions:
                fn = self.functions[key]
                ps = [z for z in children(fn) if z.get('kind') == 'ParmVarDecl']
                body = [z for z in children(fn) if z.get('kind') == 'CompoundStmt']
                need(ty(x) == 'int' and len(ps) == len(args) and all(ty(p) == ty(a) == 'int' for p,a in zip(ps,args))
                     and len(body) == 1, 'static helper requires integer value parameters')
                stmts = children(body[0])
                need(len(stmts) == 1 and stmts[0].get('kind') == 'ReturnStmt' and len(children(stmts[0])) == 1,
                     'static helper requires a return expression')
                expr = children(stmts[0])[0]
                allowed = {'BinaryOperator','UnaryOperator','ImplicitCastExpr','CStyleCastExpr',
                           'CXXStaticCastExpr','ParenExpr','ConstantExpr','IntegerLiteral','DeclRefExpr'}
                ids = {p['id'] for p in ps}
                need(all(z.get('kind') in allowed and (z.get('kind') != 'BinaryOperator' or z.get('opcode') != '=')
                         and (z.get('kind') != 'UnaryOperator' or z.get('opcode') == '-')
                         and (z.get('kind') != 'DeclRefExpr' or z.get('referencedDecl',{}).get('id') in ids)
                         for z in walk(expr)), 'static helper is not a pure integer expression')
                values = [self.integer(self.val(a,lane)) for a in args]
                original = self.env[lane]
                self.env[lane] = {p['id']: v for p,v in zip(ps,values)}
                try:
                    return self.checked(self.integer(self.val(expr,lane)), 'int')
                finally:
                    self.env[lane] = original
        return super().val(x, lane)

    def statement(self, x, active):
        active = [l for l in active if l not in self.dead]
        if not active: return
        k = x.get('kind'); cs = children(x)
        if k == 'ReturnStmt':
            need(not cs and not self.branch, 'static memory requires void, static early return')
            self.dead.update(active)
            return
        if k == 'IfStmt':
            need(len(cs) in {2,3} and all(type(self.val(cs[0],l)) in {int,bool} for l in active),
                 'static memory branch depends on runtime data')
        if k == 'DeclStmt' and any(self.pointer_type(ty(d)) for d in cs):
            self.steps += len(active)
            need(self.steps <= 1000000, 'static memory statement budget exceeded')
            for d in cs:
                init = children(d)
                need(d.get('kind') == 'VarDecl' and not d.get('storageClass') and len(init) <= 1
                     and (self.pointer_type(ty(d)) or ty(d) in {'int','unsigned int','float'}),
                     'unsupported static memory local', dtype=ty(d))
                for l in active:
                    value = self.val(init[0],l) if init else None
                    if value is not None and self.pointer_type(ty(d)):
                        need(isinstance(value,Ptr) and self.pointer_type(ty(d)) == (value.base,value.width),
                             'static pointer initializer type mismatch')
                    self.env[l][d['id']] = value
            return
        if k == 'CompoundAssignOperator':
            need(len(cs) == 2 and x.get('opcode') in {'+=','-='}, 'unsupported static compound assignment')
            sign = 1 if x['opcode'] == '+=' else -1
            for l in active:
                a = self.val(cs[0],l); b = self.integer(self.val(cs[1],l))
                if isinstance(a,Ptr):
                    need(self.pointer_type(ty(cs[0])) == (a.base,a.width) and ty(cs[1]) == 'int',
                         'static pointer increment type mismatch')
                    value = Ptr(a.slot,a.offset+sign*b*a.width,a.width,a.base)
                else:
                    need(ty(cs[0]) == ty(cs[1]) == 'int', 'static compound integer type mismatch')
                    value = self.checked(self.integer(a)+sign*b,'int')
                self.store(cs[0],l,value)
            return
        return super().statement(x,active)


def capture_memory(parsed):
    c = parsed['contract']; abi = c['parameters']; fn = parsed['function']
    ps = [z for z in children(fn) if z.get('kind') == 'ParmVarDecl']
    if not abi or len(ps) != len(abi): return None
    for p,a in zip(ps,abi):
        base = {'f32':'float','i32':'int'}.get(a['dtype'])
        if (base is None or ty(p) != base+' *' or a['mode'] not in {'input','output'}
            or not a['shape'] or any(type(d) is not int or d <= 0 for d in a['shape'])
            or a['mode'] == 'output' and (p.get('type',{}).get('qualType','')).startswith('const ')):
            return None
    outs = [i for i,a in enumerate(abi) if a['mode'] == 'output']
    if len(outs) != 1 or not any(a['mode'] == 'input' for a in abi): return None
    if (c['shared_mem'] != 0 or c['grid'][1:] != [1,1] or c['block'][1:] != [1,1]
        or any(type(d) is not int or d <= 0 for d in c['grid']+c['block'])
        or c['block'][0] > 1024 or c['grid'][0]*c['block'][0] > 4096): return None
    body = next((z for z in children(fn) if z.get('kind') == 'CompoundStmt'),None)
    if body is None or any(z.get('kind') in {'ForStmt','WhileStmt','DoStmt'} for z in walk(body)): return None
    it = MemoryInterpreter(parsed,abi,ps)
    # Complete launch, including each guard and each read/write in every block.
    for bx in range(c['grid'][0]):
        it.bx = bx; it.env = [{} for _ in range(c['block'][0])]; it.dead = set()
        it.statement(body,list(range(c['block'][0])))
    s = outs[0]; n = math.prod(abi[s]['shape'])
    need(sorted(it.writes) == [(s,i) for i in range(n)], 'static memory output coverage is not exact', expected=n, actual=len(it.writes))
    mapping = []
    for i in range(n):
        op,t,meta,args = it.g.nodes[it.writes[s,i].id]
        if op != 'read': return None
        mapping.append(meta)
    # Compression is based on all source offsets, never a first-block sample.
    runs = []; start = 0
    for end in range(1,n+1):
        if end == n or mapping[end] != (mapping[start][0],mapping[start][1]+end-start):
            runs.append((end,mapping[start][0],mapping[start][1]-start))
            start = end
    return {'parameters':abi,'shape':tuple(abi[s]['shape']),'store':s,
            'expression':{'op':'static_memory','runs':runs}}


def capture(parsed, context, registry):
    try:
        result = capture_memory(parsed)
    except LiftError as error:
        if error.kind != 'capability_missing':
            raise
        try:
            return bounded_f32.capture(parsed, context, registry)
        except LiftError as fallback_error:
            if fallback_error.kind != 'capability_missing':
                raise
            raise error from fallback_error
    return result if result is not None else bounded_f32.capture(parsed, context, registry)


def emit(program, context, registry):
    e = program['expression']
    if e['op'] != 'static_memory': return bounded_f32.emit(program,context,registry)
    abi = program['parameters']; s = program['store']; shape = abi[s]['shape']
    coords = tuple(f'c{i}' for i in range(len(shape)))
    anns = ', '.join(f"arg{i}: I.{'In' if a['mode'] == 'input' else 'Out'}[I.{a['dtype']}, {tuple(a['shape'])}]" for i,a in enumerate(abi))
    headers = parallel_headers(f'arg{s}',coords)
    indent = '    '*(len(coords)+1)
    linear = ' + '.join(f'{v} * {math.prod(shape[i+1:])}' for i,v in enumerate(coords))
    lines = ['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*headers,
             indent+f'linear = {linear}']
    alternatives = []
    for end,slot,delta in e['runs']:
        address = f'(linear + {delta})' if delta >= 0 else f'(linear - {-delta})'
        dims = abi[slot]['shape']; indices = []
        for i,dim in enumerate(dims):
            stride = math.prod(dims[i+1:])
            index = address if stride == 1 else f'({address} // {stride})'
            if i: index = f'({index} % {dim})'
            indices.append(index)
        alternatives.append((end,f'arg{slot}[{", ".join(indices)}]'))
    value = select_ranges('linear',alternatives)
    lines.append(indent+f'arg{s}[{", ".join(coords)}] = {value}')
    return '\n'.join(lines)+'\n'


def register(registry):
    registry.stage('cuda.static_memory_or_simt','cuda_ast','pointwise',capture)
    registry.stage('intentdsl.static_memory_or_simt','pointwise','intentdsl_source',emit)
