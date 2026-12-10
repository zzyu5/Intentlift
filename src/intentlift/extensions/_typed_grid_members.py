"""Enumerate complete bounded grid-stride domain and lower typed member expressions."""
import itertools
import math
import operator
from intentlift.core.errors import require
from ._cuda_ast import children,qual_type,callee,callee_declaration

OPS={'+':operator.add,'-':operator.sub,'*':operator.mul,'%':operator.mod}
def capture(parsed,context,registry):
    fn,c=parsed['function'],parsed['contract'];abi=c['parameters']
    if len(abi)<2 or any(a['dtype']!='f16' for a in abi) or sum(a['mode']!='input' for a in abi)!=1:return None
    ps=[p for p in children(fn) if p['kind']=='ParmVarDecl']
    if len(ps)!=len(abi):return None
    bindings={}
    for i,(p,a) in enumerate(zip(ps,abi)):
        t=qual_type(p).replace('__restrict','').strip()
        if not (t.removeprefix('const ') in {'__half *','half *'} and p['name']==a['name']
                and a['mode'] in {'input','output','inout'} and (a['mode']=='input' or not t.startswith('const '))
                and 1<=len(a['shape'])<=3 and all(type(d)==int and d>0 for d in a['shape'])):return None
        bindings[p['id']]={**a,'slot':i}
    b=next((s for s in children(fn) if s['kind']=='CompoundStmt'),None);ss=children(b) if b else []
    if not(ss and all(s['kind']=='DeclStmt' for s in ss[:-1]) and ss[-1]['kind']=='ForStmt'):return None
    output=next(i for i,a in enumerate(abi) if a['mode']!='input');shape=tuple(abi[output]['shape']);n=math.prod(shape)
    grid,block=c['grid'],c['block']
    require(0<n<=1048576 and c['shared_mem']==0 and len(grid)==len(block)==3
            and all(type(v)==int and 0<v<=1024 for v in grid+block)
            and block[1:]==[1,1] and math.prod(grid)*block[0]<=1048576,
            'typed grid launch outside bounded proof',kind='capability_missing')
    loop=children(ss[-1]);require(len(loop)==5 and loop[1]=={} and loop[0]['kind']=='DeclStmt'
            and len(children(loop[0]))==1 and loop[4]['kind']=='CompoundStmt',
            'typed grid expects initialized iterator and scalar body',kind='capability_missing')
    iv=children(loop[0])[0]
    require(iv['kind']=='VarDecl' and qual_type(iv) in {'int','unsigned int'} and len(children(iv))==1,
            'typed grid requires initialized integer iterator',kind='capability_missing')
    def peel(node):
        while node['kind'] in {'ImplicitCastExpr','ParenExpr','MaterializeTemporaryExpr','CXXBindTemporaryExpr','ExprWithCleanups','ConstantExpr'}:
            require(len(children(node))==1 and (node['kind']!='ImplicitCastExpr' or
                    node.get('castKind') in {'LValueToRValue','NoOp','ArrayToPointerDecay','IntegralCast'}),
                    'unsupported scalar value conversion',kind='capability_missing',cast_kind=node.get('castKind'))
            node=children(node)[0]
        return node
    def ref(x,key):
        x=peel(x);return x['kind']=='DeclRefExpr' and x['referencedDecl']['id']==key
    def integer(node,env):
        k=node['kind'];ty=qual_type(node)
        require(ty in {'int','unsigned int'},'unsupported grid integer type',kind='capability_missing',dtype=ty)
        if k in {'ImplicitCastExpr','ParenExpr','ConstantExpr','CStyleCastExpr'}:
            require(len(children(node))==1 and (k in {'ParenExpr','ConstantExpr'} or node.get('castKind') in
                    {'IntegralCast','LValueToRValue','NoOp'}),'unsupported integer conversion',kind='capability_missing')
            v=integer(children(node)[0],env)
            if node.get('castKind')=='IntegralCast' and ty=='unsigned int':v%=1<<32
        elif k=='IntegerLiteral':v=int(node['value'])
        elif k=='DeclRefExpr':
            key=node['referencedDecl']['id'];require(key in env,'unbound integer local',kind='capability_missing');v=env[key]
        elif k=='PseudoObjectExpr':
            def walk(x):
                yield x
                for ch in children(x):yield from walk(ch)
            refs={x.get('referencedDecl',{}).get('name') for x in walk(node) if x['kind']=='DeclRefExpr'}
            members={x.get('name') for x in walk(node) if x['kind']=='MemberExpr'}
            require(len(refs)==len(members)==1 and next(iter(refs)) in {'blockIdx','threadIdx','blockDim','gridDim'}
                    and next(iter(members)) in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},
                    'unknown launch coordinate',kind='capability_missing')
            v=env[next(iter(refs))]['xyz'.index(next(iter(members))[-1])]
        else:
            require(k=='BinaryOperator' and node.get('opcode') in OPS and len(children(node))==2,
                    'unsupported grid integer expression',kind='capability_missing',node_kind=k)
            a,b=(integer(x,env) for x in children(node));op=node['opcode']
            require(op!='%' or a>=0 and b>0,'undefined integer remainder',kind='capability_missing')
            v=OPS[op](a,b)
        require((0<=v<1<<32 if ty=='unsigned int' else -(1<<31)<=v<1<<31),
                'integer expression overflow',kind='capability_missing')
        return v
    cond,step,inner=loop[2:]
    require(cond['kind']=='BinaryOperator' and cond.get('opcode')=='<' and ref(children(cond)[0],iv['id'])
            and step['kind']=='BinaryOperator' and step.get('opcode')=='=' and ref(children(step)[0],iv['id']),
            'typed loop requires exclusive bound and additive step',kind='capability_missing')
    inc=peel(children(step)[1]);require(inc['kind']=='BinaryOperator' and inc.get('opcode')=='+'
            and ref(children(inc)[0],iv['id']),'typed grid step must add stride',kind='capability_missing')
    members=children(inner)
    require(members and all(s['kind']=='DeclStmt' for s in members[:-2]) and
            members[-2]['kind']=='BinaryOperator',
            'typed grid requires locals, optional update and one store',kind='capability_missing',
            statement_kinds=[s['kind'] for s in members])
    def assign(node):
        node=peel(node)
        if node['kind']=='BinaryOperator' and node.get('opcode')=='=' and len(children(node))==2:return children(node)
        if node['kind']=='CXXOperatorCallExpr':
            f,args=callee(node);d=callee_declaration(f)
            require(d['name']=='operator=' and len(args)==2 and qual_type(node)=='__half',
                    'unexpected half assignment overload',kind='capability_missing')
            return args
        require(False,'expected typed scalar assignment',kind='capability_missing',node_kind=node['kind'])
    dst,rhs=assign(members[-1])
    def access(node,env,mode):
        node=peel(node)
        require(node['kind']=='ArraySubscriptExpr' and len(children(node))==2,
                'expected direct view subscript',kind='capability_missing',node_kind=node['kind'])
        base,index=children(node);base=peel(base)
        require(base['kind']=='DeclRefExpr' and base['referencedDecl']['id'] in bindings,
                'view must refer to ABI pointer',kind='capability_missing')
        a=bindings[base['referencedDecl']['id']]
        require(a['mode'] in {mode,'inout'},'view effect mismatch',kind='capability_missing')
        i=integer(index,env)
        require(0<=i<math.prod(a['shape']),'view subscript out of bounds',kind='capability_missing',slot=a['slot'],index=i)
        return a,i
    executions=[]
    for coord in itertools.product(*(range(g) for g in grid)):
        for lane in range(block[0]):
            env={'blockIdx':coord,'threadIdx':(lane,0,0),'blockDim':tuple(block),'gridDim':tuple(grid)}
            for s in ss[:-1]:
                require(len(children(s))==1,'integer declaration must have one local',kind='capability_missing')
                d=children(s)[0]
                require(d['kind']=='VarDecl' and qual_type(d) in {'int','unsigned int'} and len(children(d))==1
                        and not d.get('storageClass'),'grid local must be initialized integer',kind='capability_missing')
                env[d['id']]=integer(children(d)[0],env)
            pos=integer(children(iv)[0],env);bound=integer(children(cond)[1],env);stride=integer(children(inc)[1],env)
            require(stride>0,'grid stride must be positive',kind='capability_missing')
            while pos<bound:
                require(len(executions)<n,'grid performs excessive stores',kind='capability_missing')
                local=dict(env);local[iv['id']]=pos
                a,index=access(dst,local,'output')
                require(a['slot']==output,'store to unexpected output',kind='capability_missing')
                executions.append((index,local))
                pos+=stride
                require(pos<1<<31,'grid iterator overflow',kind='capability_missing')
    targets=tuple(x for x,_ in executions)
    require(len(targets)==n and sorted(targets)==list(range(n)),
            'grid stores do not cover output exactly once',kind='capability_missing')
    def read(node):
        indices=[];info=None
        for _,env in executions:
            a,i=access(node,env,'input')
            if info is None:info=a
            require(a['slot']==info['slot'],'inconsistent source binding',kind='capability_missing')
            indices.append(i)
        dims=tuple(info['shape']);axes=None
        for candidate in itertools.combinations(range(len(shape)),len(dims)):
            if tuple(shape[a] for a in candidate)!=dims:continue
            def project(index):
                coords=[]
                for d in reversed(shape):coords.append(index%d);index//=d
                coords=coords[::-1];v=0
                for a,d in zip(candidate,dims):v=v*d+coords[a]
                return v
            if all(project(t)==i for t,i in zip(targets,indices)):
                axes=candidate;break
        require(axes is not None,'read mapping unproven on full grid',kind='capability_missing',slot=info['slot'])
        return {'op':'read','slot':info['slot'],'axes':axes}
    locals={}
    def expr(node):
        node=peel(node);k=node['kind'];ty=qual_type(node)
        if k=='CXXConstructExpr':
            require(ty=='__half' and len(children(node))==1 and
                    node.get('ctorType',{}).get('qualType','void (const __half &) noexcept')=='void (const __half &) noexcept',
                    'unsupported half constructor',kind='capability_missing')
            return expr(children(node)[0])
        if k=='DeclRefExpr':
            key=node['referencedDecl']['id'];require(key in locals,'unbound scalar local',kind='capability_missing')
            return locals[key]
        if k=='ArraySubscriptExpr':
            require(ty in {'__half','const __half'},'incorrect storage type',kind='capability_missing')
            return read(node)
        if k=='FloatingLiteral':
            require(ty=='float' and math.isfinite(float(node['value'])),'unsupported float literal',kind='capability_missing')
            return {'op':'literal','value':float(node['value'])}
        if k in {'CallExpr','CXXOperatorCallExpr'}:
            f,args=callee(node);d=callee_declaration(f);name=d['name'];sig=qual_type(d)
            if name=='operator+' and k=='CXXOperatorCallExpr':
                require(ty=='__half' and sig=='__half (const __half &, const __half &)' and len(args)==2
                        and all(qual_type(a)=='const __half' for a in args),
                        'half addition signature mismatch',kind='capability_missing',argument_types=[qual_type(a) for a in args])
                a,b=(expr(v) for v in args)
                return {'op':'cast','dtype':'f16','args':[{'op':'add','spelling':'+','args':[
                    {'op':'cast','dtype':'f32','args':[a]},{'op':'cast','dtype':'f32','args':[b]}]}]}
            if name=='__half2float':
                require(ty=='float' and sig=='float (const __half)' and len(args)==1,
                        'half widening signature mismatch',kind='capability_missing')
                return {'op':'cast','dtype':'f32','args':[expr(args[0])]}
            if name=='__float2half_rn':
                require(ty=='__half' and sig=='__half (const float)' and len(args)==1,
                        'half narrowing signature mismatch',kind='capability_missing')
                return {'op':'cast','dtype':'f16','args':[expr(args[0])]}
            if name=='tanhf':
                require(ty=='float' and sig=='float (float)' and len(args)==1 and qual_type(args[0])=='float',
                        'tanh signature mismatch',kind='capability_missing')
                return {'op':'math','name':'tanh','args':[expr(args[0])]}
            require(False,'unsupported typed scalar call',kind='capability_missing',callee=name)
        if k=='BinaryOperator' and ty=='float' and node.get('opcode') in registry.binary:
            op=node['opcode'];rule=registry.binary[op]
            require(rule['spelling']==op and len(children(node))==2 and
                    all(qual_type(ch)=='float' for ch in children(node)),
                    'float operation type mismatch',kind='capability_missing')
            return {'op':rule['intent'],'spelling':op,'args':[expr(ch) for ch in children(node)]}
        require(False,'unsupported typed scalar expression',kind='capability_missing',node_kind=k,dtype=ty)
    for s in members[:-2]:
        require(len(children(s))==1,'scalar declaration requires one local',kind='capability_missing')
        d=children(s)[0]
        require(d['kind']=='VarDecl' and qual_type(d) in {'__half','float'} and len(children(d))==1
                and not d.get('storageClass'),'scalar local requires initializer',kind='capability_missing')
        locals[d['id']]=expr(children(d)[0])
    target,value=assign(members[-2]);target=peel(target)
    require(target['kind']=='DeclRefExpr' and target['referencedDecl']['id'] in locals
            and qual_type(target)=='float','local update must target f32 variable',kind='capability_missing')
    locals[target['referencedDecl']['id']]=expr(value)
    result=expr(rhs)
    require(qual_type(rhs)=='__half','store value must be half',kind='capability_missing')
    return {'parameters':abi,'shape':shape,'store':output,'expression':{'op':'typed_grid_member','value':result}}
