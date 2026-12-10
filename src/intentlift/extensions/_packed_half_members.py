"""Bounded full-grid proof and typed scalarization of packed half vector members."""
import itertools
import math
import operator
from intentlift.core.errors import require
from ._cuda_ast import children,qual_type,walk,callee,callee_declaration
from ._dsl_emit import parallel_headers

OPS={'+':operator.add,'-':operator.sub,'*':operator.mul,'>>':operator.rshift}
def need(ok,msg,**kw):require(ok,msg,kind='capability_missing',**kw)
def capture(parsed,context,registry):
    abi=parsed['contract']['parameters'];fn=parsed['function'];contract=parsed['contract']
    if len(abi)!=2 or [a['mode'] for a in abi]!=['inout','input'] or any(a['dtype']!='f16' for a in abi):return None
    ps=[p for p in children(fn) if p.get('kind')=='ParmVarDecl']
    if len(ps)!=2 or any(p.get('name')!=a['name'] or qual_type(p).replace('__restrict','').strip()!=
                         ('const __half *' if a['mode']=='input' else '__half *') for p,a in zip(ps,abi)):return None
    if any(not 1<=len(a['shape'])<=3 or any(type(d)!=int or d<=0 for d in a['shape']) for a in abi):return None
    ids={p['id']:i for i,p in enumerate(ps)}
    body=next((s for s in children(fn) if s.get('kind')=='CompoundStmt'),None)
    ss=children(body) if body else []
    if not ss or ss[-1].get('kind')!='ForStmt' or any(s.get('kind')!='DeclStmt' for s in ss[:-1]):return None
    parts=children(ss[-1]);need(len(parts)==5 and parts[0]=={} and parts[1]=={} and parts[4].get('kind')=='CompoundStmt',
                              'packed loop must reuse initialized integer local')
    cond,step=parts[2:4];members=children(parts[4])
    need(len(members)>=2 and all(s.get('kind') in {'DeclStmt','BinaryOperator'} for s in members[:-1]),
         'packed body must contain vector declarations and updates followed by one store')
    grid,block=contract['grid'],contract['block'];shape=tuple(abi[0]['shape']);n=math.prod(shape)
    need(contract['shared_mem']==0 and len(grid)==len(block)==3 and block[1:]==[1,1]
         and all(type(v)==int and 0<v<=1024 for v in grid+block) and 0<n<=1048576 and
         math.prod(grid)*block[0]<=1048576,'packed launch outside bounded proof')
    def peel(x):
        while x.get('kind') in {'ImplicitCastExpr','ParenExpr','MaterializeTemporaryExpr','CXXBindTemporaryExpr','ExprWithCleanups','ConstantExpr'}:
            if x['kind']=='ImplicitCastExpr':need(x.get('castKind') in {'LValueToRValue','NoOp','ArrayToPointerDecay'},
                                                 'unsupported packed value conversion',cast_kind=x.get('castKind'))
            need(len(children(x))==1,'packed value wrapper must have one operand',node_kind=x['kind'])
            x=children(x)[0]
        return x
    def integer(x,env):
        k=x.get('kind');ty=qual_type(x)
        need(ty in {'int','unsigned int'},'unsupported schedule integer type',dtype=ty)
        if k in {'ImplicitCastExpr','CStyleCastExpr','ParenExpr','ConstantExpr'}:
            need(len(children(x))==1 and (k in {'ParenExpr','ConstantExpr'} or x.get('castKind') in
                 {'IntegralCast','LValueToRValue','NoOp'}),'unsupported integer cast',cast_kind=x.get('castKind'))
            v=integer(children(x)[0],env)
            if ty=='unsigned int' and x.get('castKind')=='IntegralCast':v%=1<<32
        elif k=='IntegerLiteral':v=int(x['value'])
        elif k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id');need(key in env,'unbound schedule declaration');v=env[key]
        elif k=='PseudoObjectExpr':
            refs={z.get('referencedDecl',{}).get('name') for z in walk(x) if z.get('kind')=='DeclRefExpr'}
            names={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
            need(len(refs)==len(names)==1 and next(iter(refs)) in {'blockIdx','threadIdx','blockDim','gridDim'}
                 and next(iter(names)) in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},
                 'unsupported launch coordinate')
            v=env[next(iter(refs))]['xyz'.index(next(iter(names))[-1])]
        else:
            op=x.get('opcode');need(k=='BinaryOperator' and op in OPS and len(children(x))==2,
                 'unsupported schedule arithmetic',node_kind=k,opcode=op)
            a,b=(integer(t,env) for t in children(x))
            need(op!='>>' or a>=0 and 0<=b<32,'undefined packed shift')
            v=OPS[op](a,b)
        need(0<=v<1<<32 if ty=='unsigned int' else -(1<<31)<=v<1<<31,
             'packed integer expression exceeds type',value=v,dtype=ty)
        return v
    def ref(x,key):
        x=peel(x);return x.get('kind')=='DeclRefExpr' and x.get('referencedDecl',{}).get('id')==key
    decls=[]
    for s in ss[:-1]:
        ds=children(s);need(len(ds)==1 and ds[0].get('kind')=='VarDecl' and qual_type(ds[0]) in
                          {'int','unsigned int'} and len(children(ds[0]))==1 and not ds[0].get('storageClass'),
                          'schedule needs initialized integer locals')
        decls.append(ds[0])
    need(cond.get('kind')=='BinaryOperator' and cond.get('opcode')=='<' and len(children(cond))==2 and
         step.get('kind')=='BinaryOperator' and step.get('opcode')=='=' and len(children(step))==2,
         'packed loop needs exclusive bound and assignment step')
    iv=peel(children(cond)[0]);need(iv.get('kind')=='DeclRefExpr' and any(d['id']==iv['referencedDecl']['id'] for d in decls)
         and ref(children(step)[0],iv['referencedDecl']['id']),'loop iterator must bind an initialized integer local')
    iv_id=iv['referencedDecl']['id'];executions=[]
    for coord in itertools.product(*(range(g) for g in grid)):
        for lane in range(block[0]):
            env={'blockIdx':coord,'threadIdx':(lane,0,0),'blockDim':tuple(block),'gridDim':tuple(grid)}
            for d in decls:env[d['id']]=integer(children(d)[0],env)
            count=0
            while integer(children(cond)[0],env)<integer(children(cond)[1],env):
                need(len(executions)<n//2,'packed grid makes too many writes')
                executions.append(dict(env));count+=1
                need(count<=n//2,'packed loop exceeds bounded output extent')
                env[iv_id]=integer(children(step)[1],env)
    need(n%2==0 and len(executions)==n//2,'packed launch has holes or excess writes',expected=n//2,actual=len(executions))
    def access(x,mode):
        x=peel(x);need(x.get('kind')=='ArraySubscriptExpr' and len(children(x))==2,
                       'expected packed pointer subscript',node_kind=x.get('kind'))
        base,idx=children(x);base=peel(base)
        need(base.get('kind')=='CStyleCastExpr' and base.get('castKind')=='BitCast' and
             qual_type(base) in {'half2 *','__half2 *'} and len(children(base))==1,
             'expected bitcast from scalar half pointer')
        ptr=peel(children(base)[0]);need(ptr.get('kind')=='DeclRefExpr' and
                                        ptr.get('referencedDecl',{}).get('id') in ids,'packed pointer is not an ABI argument')
        slot=ids[ptr['referencedDecl']['id']]
        need(mode!='write' or slot==0,'packed write targets an input')
        indices=[]
        for env in executions:
            pos=integer(idx,env)
            need(0<=pos and 2*pos+1<math.prod(abi[slot]['shape']),
                 'packed access exceeds view extent',slot=slot,index=pos)
            indices.append(pos)
        return slot,indices
    store=peel(members[-1]);need(store.get('kind')=='CXXOperatorCallExpr',
                                'packed store needs resolved assignment',node_kind=store.get('kind'))
    f,args=callee(store);d=callee_declaration(f)
    need(d['name']=='operator=' and qual_type(d)=='__half2 &(const __half2 &&)' and len(args)==2,
         'unexpected packed assignment signature',signature=qual_type(d))
    slot,targets=access(args[0],'write')
    need(slot==0 and sorted(2*p+l for p in targets for l in (0,1))==list(range(n)),
         'packed stores must own every output exactly once')
    def read(x):
        s,indices=access(x,'read');dims=tuple(abi[s]['shape']);axes=None
        for candidate in itertools.combinations(range(len(shape)),len(dims)):
            if tuple(shape[a] for a in candidate)!=dims:continue
            def project(pos,l):
                flat=2*pos+l;coord=[]
                for dim in reversed(shape):coord.append(flat%dim);flat//=dim
                coord=coord[::-1];res=0
                for a,dim in zip(candidate,dims):res=res*dim+coord[a]
                return res
            if all(project(pos,l)==2*idx+l for pos,idx in zip(targets,indices) for l in (0,1)):
                axes=candidate;break
        need(axes is not None,'packed read mapping unproven over complete grid',slot=s)
        return tuple({'op':'read','slot':s,'axes':axes} for _ in (0,1))
    vals={}
    def cast(dtype,v):return {'op':'cast','dtype':dtype,'args':[v]}
    def binary(op,a,b):
        need(op in registry.binary and registry.binary[op]['spelling']==op,'unregistered float operator',opcode=op)
        return {'op':registry.binary[op]['intent'],'spelling':op,'args':[a,b]}
    def expr(x):
        x=peel(x);k=x.get('kind');ty=qual_type(x)
        if k=='CXXConstructExpr':
            need(ty in {'half2','__half2','float2'} and len(children(x))==1,
                 'unsupported packed constructor',node_kind=k,dtype=ty)
            return expr(children(x)[0])
        if k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id');need(key in vals,'unbound packed local')
            return vals[key]
        if k=='ArraySubscriptExpr':return read(x)
        if k=='MemberExpr':
            need(x.get('name') in {'x','y'} and len(children(x))==1 and ty=='float',
                 'unsupported vector member',dtype=ty)
            v=expr(children(x)[0]);need(isinstance(v,tuple) and len(v)==2,'member of non-vector')
            return v['xy'.index(x['name'])]
        if k=='FloatingLiteral':
            need(ty=='float' and math.isfinite(float(x['value'])),'non-f32 or non-finite literal')
            return {'op':'literal','value':float(x['value'])}
        if k in {'CallExpr','CXXOperatorCallExpr'}:
            f,arguments=callee(x);d=callee_declaration(f);name=d['name'];sig=qual_type(d)
            if name=='__hadd2':
                need(k=='CallExpr' and ty=='__half2' and sig=='__half2 (const __half2, const __half2)' and
                     len(arguments)==2,'unexpected packed addition signature',signature=sig)
                a,b=(expr(t) for t in arguments)
                need(all(isinstance(v,tuple) and len(v)==2 for v in (a,b)),'packed addition needs vectors')
                return tuple(cast('f16',binary('+',cast('f32',a[l]),cast('f32',b[l]))) for l in range(2))
            if name=='__half22float2':
                need(ty=='float2' and sig=='float2 (const __half2)' and len(arguments)==1,
                     'unexpected packed widening signature',signature=sig)
                v=expr(arguments[0]);need(isinstance(v,tuple) and len(v)==2,'widening needs vector')
                return tuple(cast('f32',a) for a in v)
            if name=='__float22half2_rn':
                need(ty=='__half2' and sig=='__half2 (const float2)' and len(arguments)==1,
                     'unexpected packed narrowing signature',signature=sig)
                v=expr(arguments[0]);need(isinstance(v,tuple) and len(v)==2,'narrowing needs vector')
                return tuple(cast('f16',a) for a in v)
            if name=='tanhf':
                need(ty=='float' and sig=='float (float)' and len(arguments)==1 and qual_type(arguments[0])=='float',
                     'unexpected scalar tanh signature',signature=sig)
                return {'op':'math','name':'tanh','args':[expr(arguments[0])]}
            need(False,'unsupported packed scalar call',callee=name,signature=sig)
        if k=='BinaryOperator' and ty=='float' and x.get('opcode') in registry.binary:
            op=x['opcode'];a,b=children(x)
            need(qual_type(a)==qual_type(b)=='float','mixed float operands')
            return binary(op,expr(a),expr(b))
        need(False,'unsupported packed lane expression',node_kind=k,dtype=ty,cast_kind=x.get('castKind'))
    for s in members[:-1]:
        if s['kind']=='DeclStmt':
            ds=children(s);need(len(ds)==1 and ds[0].get('kind')=='VarDecl' and len(children(ds[0]))==1
                              and qual_type(ds[0]) in {'half2','__half2','float2'},
                              'packed local requires supported vector initializer')
            vals[ds[0]['id']]=expr(children(ds[0])[0])
        else:
            need(s.get('opcode')=='=' and len(children(s))==2,'unsupported vector update')
            dst,rhs=children(s)
            need(dst.get('kind')=='MemberExpr' and dst.get('name') in {'x','y'} and len(children(dst))==1,
                 'update must target float2 lane')
            ref=peel(children(dst)[0]);key=ref.get('referencedDecl',{}).get('id')
            need(ref.get('kind')=='DeclRefExpr' and key in vals and qual_type(ref)=='float2',
                 'update must target initialized float2')
            value=expr(rhs);v=list(vals[key]);v['xy'.index(dst['name'])]=value;vals[key]=tuple(v)
    result=expr(args[1]);need(isinstance(result,tuple) and len(result)==2,'packed store needs two lanes')
    return {'parameters':abi,'shape':shape,'store':0,'expression':{'op':'packed_half_member','lanes':result}}

def emit(program):
    ps=program['parameters'];shape=program['shape'];e=program['expression'];out=f"arg{program['store']}"
    params=', '.join(f"arg{i}: I.{('InOut' if p['mode']=='inout' else 'In' if p['mode']=='input' else 'Out')}[I.{p['dtype']}, {tuple(p['shape'])}]" for i,p in enumerate(ps))
    coords=tuple(f'i{j}' for j in range(len(shape)))
    def render(v):
        op=v['op']
        if op=='read':return f"arg{v['slot']}[{', '.join(coords[a] for a in v['axes'])}]"
        if op=='literal':return f"I.f32({v['value']!r})"
        if op=='cast':return f"I.cast({render(v['args'][0])}, I.{v['dtype']})"
        if op=='math':return f"I.{v['name']}({', '.join(render(a) for a in v['args'])})"
        need('spelling' in v and len(v['args'])==2,'unsupported typed packed expression')
        return f"({render(v['args'][0])} {v['spelling']} {render(v['args'][1])})"
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',
           f'def lifted({params}):',*parallel_headers(out,coords)]
    ind='    '*(len(coords)+1)
    lines.append(ind+f"{out}[{', '.join(coords)}] = ({render(e['lanes'][0])} if {coords[-1]} % 2 == 0 else {render(e['lanes'][1])})")
    return '\n'.join(lines)+'\n'
