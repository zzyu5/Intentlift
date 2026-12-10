"""Bounded launch proof for scalar f32 stores from float2 vector loads."""
import itertools
import math
import operator
from intentlift.core.errors import require
from ._dsl_emit import parallel_headers
from ._cuda_ast import children,qual_type,walk

def need(ok,message,**kw):require(ok,message,kind='capability_missing',**kw)
OPS={'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.floordiv,'%':operator.mod}
CMP={'>=':operator.ge,'>':operator.gt,'<':operator.lt,'<=':operator.le,'==':operator.eq,'!=':operator.ne}
def capture(parsed,context,registry):
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function']
    if len(abi)!=2 or [a['mode'] for a in abi]!=['input','output'] or any(a['dtype']!='f32' for a in abi):return None
    ps=[p for p in children(fn) if p.get('kind')=='ParmVarDecl']
    if len(ps)!=2 or any(p.get('name')!=a['name'] or qual_type(p).replace('__restrict','').strip()!=('const float *' if i==0 else 'float *') for i,(p,a) in enumerate(zip(ps,abi))):return None
    if any(not 1<=len(a['shape'])<=4 or any(type(d)!=int or d<=0 for d in a['shape']) for a in abi):return None
    ss=next((children(s) for s in children(fn) if s.get('kind')=='CompoundStmt'),[])
    if not ss or ss[-1].get('kind')!='BinaryOperator' or not any(z.get('kind')=='CXXReinterpretCastExpr' and 'float2' in (qual_type(z) or '') for z in walk(fn)):return None
    grid,block=c['grid'],c['block'];shape=tuple(abi[1]['shape']);n=math.prod(shape)
    need(c['shared_mem']==0 and len(grid)==len(block)==3 and all(type(z)==int and 0<z<=1024 for z in grid+block) and math.prod(grid)*math.prod(block)<=1048576 and n<=1048576,'vector tile launch outside bounded proof')
    ids={p['id']:i for i,p in enumerate(ps)}
    def peel(x):
        while x.get('kind') in {'ImplicitCastExpr','ParenExpr','MaterializeTemporaryExpr','CXXBindTemporaryExpr','ExprWithCleanups','ConstantExpr'}:
            need(len(children(x))==1 and (x['kind']!='ImplicitCastExpr' or x.get('castKind') in {'LValueToRValue','NoOp','ArrayToPointerDecay'}),'unsupported vector tile value conversion',node_kind=x['kind'],cast_kind=x.get('castKind'))
            x=children(x)[0]
        return x
    def integer(x,env):
        k=x.get('kind');ty=qual_type(x)
        need(ty in {'int','unsigned int'},'vector tile integer type',node_kind=k,dtype=ty)
        if k in {'ImplicitCastExpr','CStyleCastExpr','ParenExpr','ConstantExpr'}:
            need(len(children(x))==1 and (k in {'ParenExpr','ConstantExpr'} or x.get('castKind') in {'IntegralCast','LValueToRValue','NoOp'}),'unsupported integer cast',cast_kind=x.get('castKind'))
            v=integer(children(x)[0],env)
            if ty=='unsigned int' and x.get('castKind')=='IntegralCast':v%=1<<32
        elif k=='IntegerLiteral':v=int(x['value'])
        elif k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id');need(key in env,'unbound integer local');v=env[key]
        elif k=='PseudoObjectExpr':
            refs={z.get('referencedDecl',{}).get('name') for z in walk(x) if z.get('kind')=='DeclRefExpr'}
            names={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
            need(len(refs)==len(names)==1 and next(iter(refs)) in {'blockIdx','threadIdx','blockDim','gridDim'} and next(iter(names)) in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'unknown launch coordinate')
            v=env[next(iter(refs))]['xyz'.index(next(iter(names))[-1])]
        else:
            op=x.get('opcode');need(k=='BinaryOperator' and op in OPS and len(children(x))==2,'unsupported tile index expression',node_kind=k,opcode=op)
            a,b=(integer(t,env) for t in children(x));need(op not in {'/','%'} or b>0 and a>=0,'undefined CUDA integer division');v=OPS[op](a,b)
        need((0<=v<1<<32 if ty=='unsigned int' else -(1<<31)<=v<1<<31),'tile index exceeds integer type',value=v,dtype=ty)
        return v
    def pointer(x,env):
        x=peel(x);k=x.get('kind')
        if k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id')
            if key in ids:return ids[key],0
            need(key in env and isinstance(env[key],tuple),'unbound pointer local');return env[key]
        need(k=='BinaryOperator' and x.get('opcode')=='+' and len(children(x))==2,'unsupported pointer arithmetic',node_kind=k)
        left,right=children(x);slot,offset=pointer(left,env)
        return slot,offset+integer(right,env)
    def access(x,env,mode):
        x=peel(x);need(x.get('kind')=='ArraySubscriptExpr' and len(children(x))==2,'expected scalar subscript',node_kind=x.get('kind'))
        b,i=children(x);slot,offset=pointer(b,env)
        need(slot==(1 if mode=='write' else 0),'incorrect pointer effect',slot=slot,mode=mode)
        index=offset+integer(i,env)
        need(0<=index<math.prod(abi[slot]['shape']),'scalar access outside view',slot=slot,index=index)
        return index
    def decl(s):
        ds=children(s);need(s.get('kind')=='DeclStmt' and len(ds)==1 and ds[0].get('kind')=='VarDecl' and len(children(ds[0]))==1 and not ds[0].get('storageClass'),'unsupported tile local',node_kind=s.get('kind'))
        return ds[0]
    declarations=[];guards=[]
    for s in ss[:-1]:
        if s['kind']=='IfStmt':
            need(len(children(s))==2 and children(s)[1].get('kind')=='ReturnStmt','unsupported tile guard')
            guards.append(children(s)[0]);continue
        d=decl(s);ty=qual_type(d)
        need(ty in {'int','unsigned int','const float *','const float *const','float2','float'},'unsupported tile declaration',dtype=ty)
        declarations.append(d)
    store=ss[-1];need(store.get('opcode')=='=' and len(children(store))==2,'tile must end in scalar assignment')
    dst,rhs=children(store)
    def guard(g,env):
        g=peel(g)
        if g.get('opcode')=='||' and g.get('kind')=='BinaryOperator':return any(guard(t,env) for t in children(g))
        need(g.get('kind')=='BinaryOperator' and g.get('opcode') in CMP and len(children(g))==2,'unsupported tile guard condition',node_kind=g.get('kind'))
        a,b=(integer(t,env) for t in children(g));return CMP[g['opcode']](a,b)
    def schedule(env):
        for s in ss[:-1]:
            if s['kind']=='IfStmt':
                if guard(children(s)[0],env):return None
                continue
            d=decl(s);ty=qual_type(d);x=children(d)[0]
            if ty in {'int','unsigned int'}:env[d['id']]=integer(x,env)
            elif ty in {'const float *','const float *const'}:env[d['id']]=pointer(x,env)
        return env
    executions=[]
    for bc in itertools.product(*(range(z) for z in grid)):
        for tc in itertools.product(*(range(z) for z in block)):
            env=schedule({'blockIdx':bc,'threadIdx':tc,'blockDim':tuple(block),'gridDim':tuple(grid)})
            if env is None:continue
            target=access(dst,env,'write');executions.append((target,env))
            need(len(executions)<=n,'too many vector tile stores')
    targets=[p for p,_ in executions]
    need(len(targets)==n and sorted(targets)==list(range(n)),'tile writes do not cover output exactly once',expected=n,actual=len(targets))
    def read_vector(x):
        indices=[]
        for target,env in executions:
            z=peel(x)
            need(z.get('kind')=='UnaryOperator' and z.get('opcode')=='*' and len(children(z))==1,'packed load must dereference pointer',node_kind=z.get('kind'))
            bit=peel(children(z)[0]);need(bit.get('kind')=='CXXReinterpretCastExpr' and len(children(bit))==1 and 'float2' in (qual_type(bit) or ''),'packed load needs float2 reinterpret cast',node_kind=bit.get('kind'))
            slot,pos=pointer(children(bit)[0],env);need(slot==0 and pos%2==0 and pos>=0 and pos+1<math.prod(abi[0]['shape']),'packed load alignment or extent',slot=slot,index=pos)
            indices.append(pos)
        by_target=dict(zip(targets,indices));origin=by_target[0];strides=[]
        for axis,dim in enumerate(shape):
            step=math.prod(shape[axis+1:]);strides.append(by_target[step]-origin if dim>1 else 0)
        for t,pos in zip(targets,indices):
            rem=t;coords=[]
            for dim in reversed(shape):coords.append(rem%dim);rem//=dim
            coords=coords[::-1]
            need(origin+sum(v*s for v,s in zip(coords,strides))==pos,'packed read mapping unproven on complete launch',target=t,index=pos)
        return tuple({'op':'read','offset':origin+lane,'strides':strides} for lane in (0,1))
    vals={}
    def expr(x):
        x=peel(x);k=x.get('kind');ty=qual_type(x)
        if k=='CXXConstructExpr':
            need(ty=='float2' and len(children(x))==1 and 'const float2 &' in x.get('ctorType',{}).get('qualType','void (const float2 &) noexcept'),'unexpected float2 constructor',dtype=ty)
            return expr(children(x)[0])
        if k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id');need(key in vals,'unbound float local');return vals[key]
        if k=='UnaryOperator' and ty in {'const float2','float2'}:return read_vector(x)
        if k=='MemberExpr':
            need(x.get('name') in {'x','y'} and len(children(x))==1 and ty=='float','unsupported packed member',dtype=ty)
            v=expr(children(x)[0]);need(isinstance(v,tuple) and len(v)==2,'float2 member base is not a vector')
            return v['xy'.index(x['name'])]
        if k=='BinaryOperator' and ty=='float' and x.get('opcode') in registry.binary:
            op=x['opcode'];a,b=children(x);need(qual_type(a)==qual_type(b)=='float' and len(children(x))==2,'mixed float operands')
            return {'op':'binary','spelling':op,'args':[expr(a),expr(b)]}
        if k=='FloatingLiteral' and ty=='float' and math.isfinite(float(x['value'])):return {'op':'literal','value':float(x['value'])}
        need(False,'unsupported tile scalar expression',node_kind=k,dtype=ty,cast_kind=x.get('castKind'))
    for d in declarations:
        if qual_type(d) in {'float2','float'}:vals[d['id']]=expr(children(d)[0])
    result=expr(rhs);need(isinstance(result,dict) and qual_type(rhs)=='float','tile store must be scalar f32')
    return {'parameters':abi,'shape':shape,'store':1,'expression':{'op':'float_vector_tile','value':result}}

def emit(program):
    abi=program['parameters'];shape=program['shape'];coords=tuple('i'+str(j) for j in range(len(shape)))
    params=', '.join(f"arg{j}: I.{('In' if a['mode']=='input' else 'Out')}[I.{a['dtype']}, {tuple(a['shape'])}]" for j,a in enumerate(abi))
    dims=tuple(abi[0]['shape'])
    def render(v):
        if v['op']=='read':
            flat=' + '.join([str(v['offset'])]+[f'{stride} * {coord}' for stride,coord in zip(v['strides'],coords) if stride])
            subs=[f'(({flat}) // {math.prod(dims[j+1:])}) % {d}' for j,d in enumerate(dims)]
            return f"arg0[{', '.join(subs)}]"
        if v['op']=='literal':return f"I.f32({v['value']!r})"
        need(v['op']=='binary','unsupported vector tile expression')
        return f"({render(v['args'][0])} {v['spelling']} {render(v['args'][1])})"
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({params}):',*parallel_headers('arg1',coords)]
    lines.append('    '*(len(coords)+1)+f"arg1[{', '.join(coords)}] = {render(program['expression']['value'])}")
    return '\n'.join(lines)+'\n'
