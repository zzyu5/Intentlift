"""Composition of bounded integer control, direct device calls and f32 SSA.

Only uniform row-private traces are compressed. Every launch instance is
interpreted independently before any coordinate substitution is allowed.
"""
import itertools
import math
import operator
from ._cuda_ast import children, qual_type, walk, callee
from . import bounded_half, bounded_scalar, half_cast_syntax
from ._dsl_emit import parallel_headers, select_ranges

class Unmatched(Exception):
    pass

def check(ok):
    if not ok:
        raise Unmatched()

INT={'int','unsigned int'}
PTR={'const float *','float *'}
BIN={'+':operator.add,'-':operator.sub,'*':operator.mul,'<<':operator.lshift,'>>':operator.rshift}
CMP={'<':operator.lt,'<=':operator.le,'>':operator.gt,'>=':operator.ge,'==':operator.eq,'!=':operator.ne}

def scalar_type(n):
    return (qual_type(n) or '').replace('__restrict','').strip()

def capture_rows(parsed):
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function']
    ps=[n for n in children(fn) if n.get('kind')=='ParmVarDecl']
    # Establish ABI and effects before examining call/loop internals.
    check(len(abi)==len(ps) and len(abi)>=2)
    check(all(a['kind']=='pointer' and a['dtype']=='f32' and a['mode'] in {'input','output'} and len(a['shape'])==2 and all(type(d)==int and d>0 for d in a['shape']) for a in abi))
    check(all(scalar_type(p)==('const float *' if a['mode']=='input' else 'float *') for p,a in zip(ps,abi)))
    outs=[i for i,a in enumerate(abi) if a['mode']=='output'];check(len(outs)==1)
    out=outs[0];rows,width=abi[out]['shape']
    check(all(a['shape'][0]==rows for a in abi))
    grid,block=c['grid'],c['block']
    check(c['shared_mem']==0 and len(grid)==len(block)==3 and all(type(z)==int and z>0 for z in grid+block))
    check(math.prod(grid)*math.prod(block)<=4096 and rows*width<=65536)
    check(any(n.get('kind')=='CallExpr' and qual_type(n)=='void' for n in walk(fn)))
    functions=parsed.get('device_functions',{})
    traces=[];covered=set();budget=[0]
    for bc in itertools.product(*(range(z) for z in grid)):
      for tc in itertools.product(*(range(z) for z in block)):
        ops=[];stores=[];active=[]
        def tick():
            budget[0]+=1;check(budget[0]<=2000000)
        def add(op,*args):
            ops.append((op,)+args);check(len(ops)<=8192)
            return ('v',len(ops)-1)
        def bounded(v,ty):
            check(type(v)==int)
            check(0<=v<2**32 if ty=='unsigned int' else -2**31<=v<2**31)
            return v
        def value(n,env):
            tick();k=n.get('kind');ty=scalar_type(n);xs=children(n)
            if k in {'ParenExpr','ConstantExpr'}:
                check(len(xs)==1);return value(xs[0],env)
            if k in {'ImplicitCastExpr','CStyleCastExpr'}:
                check(len(xs)==1);ck=n.get('castKind');src=scalar_type(xs[0])
                if ck in {'NoOp','LValueToRValue'}:
                    check(ty==src or ty.replace('const ','')==src.replace('const ',''));return value(xs[0],env)
                if ck=='IntegralCast':
                    check(ty in INT and src in INT);v=value(xs[0],env)
                    return bounded(v%2**32 if ty=='unsigned int' else v,ty)
                if ck=='IntegralToFloating':
                    check(ty=='float' and src in INT);v=value(xs[0],env)
                    return add('literal',float(v))
                raise Unmatched()
            if k=='IntegerLiteral':
                check(ty in INT);return bounded(int(n['value']),ty)
            if k=='FloatingLiteral':
                check(ty=='float' and math.isfinite(float(n['value'])));return add('literal',float(n['value']))
            if k=='DeclRefExpr':
                key=n.get('referencedDecl',{}).get('id');check(key in env and env[key] is not None);return env[key]
            if k=='PseudoObjectExpr':
                refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(n) if z.get('kind')=='DeclRefExpr'}
                members={z.get('name') for z in walk(n) if z.get('kind')=='MemberExpr'}
                check(len(refs)==len(members)==1);name,rt=next(iter(refs));m=next(iter(members))
                check(name in {'threadIdx','blockIdx','blockDim','gridDim'} and rt=='const __cuda_builtin_'+name+'_t' and m in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'})
                return {'threadIdx':tc,'blockIdx':bc,'blockDim':block,'gridDim':grid}[name]['xyz'.index(m[-1])]
            if k=='UnaryOperator' and n.get('opcode')=='&':
                check(len(xs)==1);return address(xs[0],env)
            if k=='ArraySubscriptExpr':
                slot,pos=address(n,env);check(abi[slot]['mode']=='input');return add('read',slot,pos)
            if k=='BinaryOperator':
                check(len(xs)==2);op=n.get('opcode');a=value(xs[0],env);b=value(xs[1],env)
                if ty=='float':
                    check(op in {'+','-','*','/'} and all(scalar_type(z)=='float' for z in xs));return add(op,a,b)
                if ty in PTR:
                    check(op=='+' and isinstance(a,tuple) and a[0]=='p' and type(b)==int);return ('p',a[1],a[2]+b)
                check(all(scalar_type(z) in INT for z in xs) and type(a)==type(b)==int)
                if op in CMP:
                    check(ty=='bool');return CMP[op](a,b)
                check(ty in INT)
                if op in {'<<','>>'}:check(0<=b<32 and a>=0)
                if op in {'/','%'}:
                    check(a>=0 and b>0);v=a//b if op=='/' else a%b
                else:
                    check(op in BIN);v=BIN[op](a,b)
                if ty=='unsigned int':v%=2**32
                return bounded(v,ty)
            raise Unmatched()
        def address(n,env):
            check(n.get('kind')=='ArraySubscriptExpr' and len(children(n))==2)
            b,i=children(n);p=value(b,env);v=value(i,env)
            check(isinstance(p,tuple) and p[0]=='p' and type(v)==int)
            slot,pos=p[1],p[2]+v
            check(0<=pos<math.prod(abi[slot]['shape']))
            return slot,pos
        def assign(lhs,v,env):
            if lhs.get('kind')=='DeclRefExpr':
                key=lhs.get('referencedDecl',{}).get('id');check(key in env)
                ty=scalar_type(lhs);check(ty=='float' and isinstance(v,tuple) and v[0]=='v' or ty in INT and type(v)==int)
                env[key]=v;return
            slot,pos=address(lhs,env);check(slot==out and isinstance(v,tuple) and v[0]=='v');stores.append((pos,v))
        def statement(n,env,depth=0):
            tick();check(depth<=16);k=n.get('kind');xs=children(n)
            if k=='CompoundStmt':
                for s in xs:statement(s,env,depth)
            elif k=='DeclStmt':
                for d in xs:
                    ty=scalar_type(d);check(d.get('kind')=='VarDecl' and ty in INT|PTR|{'float'} and not d.get('storageClass') and len(children(d))<=1)
                    env[d['id']]=value(children(d)[0],env) if children(d) else None
            elif k in {'BinaryOperator','CompoundAssignOperator'} and n.get('opcode') in {'=','+=','-='}:
                check(len(xs)==2);lhs,rhs=xs;v=value(rhs,env)
                if n['opcode']!='=':
                    check(scalar_type(lhs)==scalar_type(rhs)=='float');v=add(n['opcode'][0],value(lhs,env),v)
                assign(lhs,v,env)
            elif k=='UnaryOperator' and n.get('opcode')=='++':
                check(len(xs)==1 and xs[0].get('kind')=='DeclRefExpr' and scalar_type(xs[0]) in INT)
                key=xs[0]['referencedDecl']['id'];env[key]=bounded(value(xs[0],env)+1,scalar_type(xs[0]))
            elif k=='ForStmt':
                check(len(xs)==5 and xs[1]=={} and xs[0].get('kind')=='DeclStmt' and scalar_type(xs[2])=='bool')
                statement(xs[0],env,depth);count=0
                while value(xs[2],env):
                    count+=1;check(count<=4096);statement(xs[4],env,depth);statement(xs[3],env,depth)
            elif k=='CallExpr':
                ref,args=callee(n);fid=ref.get('referencedDecl',{}).get('id');check(fid in functions and fid not in active and qual_type(n)=='void')
                f=functions[fid];params=[p for p in children(f) if p.get('kind')=='ParmVarDecl'];bodies=[p for p in children(f) if p.get('kind')=='CompoundStmt']
                check(len(params)==len(args) and len(bodies)==1 and all(scalar_type(p) in INT|PTR|{'float'} and scalar_type(p)==scalar_type(a) for p,a in zip(params,args)))
                vals=[value(a,env) for a in args]
                # Address-of subscripts return a checked pointer, not a scalar address pair.
                local=dict(zip([p['id'] for p in params],vals));active.append(fid)
                statement(bodies[0],local,depth+1);active.pop()
            else:raise Unmatched()
        # Address-of must retain its pointer tag; address() itself returns slot,offset.
        original_value=value
        def value(n,env):
            if n.get('kind')=='UnaryOperator' and n.get('opcode')=='&':
                check(len(children(n))==1);slot,pos=address(children(n)[0],env);return ('p',slot,pos)
            return original_value(n,env)
        env={p['id']:('p',i,0) for i,p in enumerate(ps)}
        bodies=[p for p in children(fn) if p.get('kind')=='CompoundStmt'];check(len(bodies)==1)
        statement(bodies[0],env)
        check(len(stores)==width)
        row=stores[0][0]//width
        check(sorted(p for p,v in stores)==list(range(row*width,(row+1)*width)))
        check(row not in covered);covered.add(row)
        normalized=[]
        for op in ops:
            if op[0]=='read':
                _,slot,pos=op;w=abi[slot]['shape'][1]
                check(pos//w==row);normalized.append(('read',slot,pos%w))
            else:normalized.append(op)
        writes=sorted((p%width,v) for p,v in stores)
        trace=(normalized,writes)
        if traces:check(trace==traces[0])
        else:traces.append(trace)
    check(covered==set(range(rows)))
    return {'parameters':abi,'shape':abi[out]['shape'],'store':out,'expression':{'op':'serial_rows','trace':traces[0]}}

def capture(parsed,context,registry):
    try:return capture_rows(parsed)
    except Unmatched:
        if parsed.get("device_functions"):
            return bounded_scalar.capture(parsed, context, registry)
        return half_cast_syntax.capture(parsed, context, registry)

def emit(program,context,registry):
    e=program['expression']
    if e['op']!='serial_rows':return bounded_half.emit(program,context,registry)
    abi=program['parameters'];out=program['store']
    args=', '.join(f"arg{i}: I.{('In' if a['mode']=='input' else 'Out')}[I.f32, {tuple(a['shape'])}]" for i,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers(f'arg{out}',('row',))]
    ops,writes=e['trace']
    for i,op in enumerate(ops):
        if op[0]=='literal':rhs=f'I.f32({op[1]!r})'
        elif op[0]=='read':rhs=f'arg{op[1]}[row, {op[2]}]'
        else:rhs=f'v{op[1][1]} {op[0]} v{op[2][1]}'
        lines.append(f'        v{i} = {rhs}')
    lines.append(f'        for col in I.parallel(arg{out}.dim(1)):')
    rhs = select_ranges('col', ((col + 1, f'v{value[1]}') for col, value in writes))
    lines.append(f'            arg{out}[row, col] = {rhs}')
    return '\n'.join(lines)+'\n'

def register(registry):
    registry.stage('cuda.serial_rows','cuda_ast','pointwise',capture)
    registry.stage('intentdsl.serial_rows','pointwise','intentdsl_source',emit)
