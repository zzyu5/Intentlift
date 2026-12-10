"""Lift independent float4 component SSA after proving complete scalar ownership."""
import math
from intentlift.core.errors import require
from ._cuda_ast import children, unwrap, qual_type, callee, assignment
from ._cuda_math import capture_math

def walk(n):
    yield n
    for c in children(n):yield from walk(c)

def capture(parsed,context,registry):
    fn=parsed['function']; contract=parsed['contract'];abi=contract['parameters']
    body=next((n for n in children(fn) if n['kind']=='CompoundStmt'),None)
    if body is None:return None
    ss=children(body)
    if len(ss)!=4 or [s['kind'] for s in ss]!=['DeclStmt','DeclStmt','IfStmt','ForStmt']:return None
    params=[p for p in children(fn) if p['kind']=='ParmVarDecl']
    if len(params)!=len(abi) or not abi:return None
    if any(p['dtype']!='f32' or len(p['shape'])!=1 or p['mode'] not in {'input','output'} or
           qual_type(d).replace('const ','').replace('__restrict ','').strip()!='float *' or
           (p['mode']=='output' and qual_type(d).startswith('const ')) or p['name']!=d['name']
           for p,d in zip(abi,params)):return None
    outs=[k for k,p in enumerate(abi) if p['mode']=='output']
    if len(outs)!=1:return None
    n=abi[outs[0]]['shape'][0];grid=contract['grid'];block=contract['block']
    if not (0<n<=1048576 and grid==[1,1,1] and block[1:]==[1,1] and
            0<block[0]<=1024 and contract['shared_mem']==0):return None
    bindings={d['id']:k for k,d in enumerate(params)}
    ds=[]
    for s in ss[:2]:
        if len(children(s))!=1:return None
        d=children(s)[0]
        if d['kind']!='VarDecl' or len(children(d))!=1 or qual_type(d) not in {'uint64_t','unsigned long','unsigned long long'}:return None
        ds.append(d)
    iv,count=ds
    def integer(node,env,lane):
        k=node['kind'];t=qual_type(node)
        if k in {'ImplicitCastExpr','CStyleCastExpr','ParenExpr','ConstantExpr'}:
            require(len(children(node))==1 and (k in {'ParenExpr','ConstantExpr'} or node.get('castKind') in {'NoOp','IntegralCast','LValueToRValue'}),'unsupported vector index cast',kind='capability_missing')
            v=integer(children(node)[0],env,lane)
        elif k=='IntegerLiteral':v=int(node['value'])
        elif k=='DeclRefExpr':
            key=node['referencedDecl']['id'];require(key in env,'unbound vector integer',kind='capability_missing');v=env[key]
        elif k=='PseudoObjectExpr':
            refs={x.get('referencedDecl',{}).get('name') for x in walk(node) if x['kind']=='DeclRefExpr'}
            members={x.get('name') for x in walk(node) if x['kind']=='MemberExpr'}
            require(len(refs)==len(members)==1 and next(iter(members))=='__fetch_builtin_x' and next(iter(refs)) in {'blockIdx','blockDim','threadIdx'},'unsupported vector launch axis',kind='capability_missing')
            v={'blockIdx':0,'blockDim':block[0],'threadIdx':lane}[next(iter(refs))]
        elif k=='BinaryOperator' and node.get('opcode') in {'+','-','*','/'}:
            a,b=(integer(x,env,lane) for x in children(node));op=node['opcode']
            require(op!='/' or b>0,'invalid vector integer division',kind='capability_missing')
            v={'+':lambda:a+b,'-':lambda:a-b,'*':lambda:a*b,'/':lambda:a//b}[op]()
        else:require(False,'unsupported vector integer expression',kind='capability_missing',node_kind=k)
        require(t in {'int','unsigned int','uint64_t','unsigned long','unsigned long long','size_t'} and 0<=v<(1<<32 if t=='unsigned int' else 1<<64), 'vector integer out of range',kind='capability_missing')
        return v
    envs=[]
    for lane in range(block[0]):
        env={};env[iv['id']]=integer(children(iv)[0],env,lane)
        env[count['id']]=integer(children(count)[0],env,lane);envs.append(env)
    br=children(ss[2]);require(len(br)==2 and br[1]['kind']=='CompoundStmt','vector branch must have one body',kind='capability_missing')
    test=unwrap(br[0]);require(test['kind']=='BinaryOperator' and test.get('opcode')=='<' and len(children(test))==2,'unsupported vector guard',kind='capability_missing')
    active=[i for i,e in enumerate(envs) if integer(children(test)[0],e,i)<integer(children(test)[1],e,i)]
    loop=children(ss[3]);require(len(loop)==5 and loop[0]['kind']=='DeclStmt' and loop[1]=={} and len(children(loop[0]))==1,'unsupported vector remainder loop',kind='capability_missing')
    j=children(loop[0])[0];require(j['kind']=='VarDecl' and len(children(j))==1 and loop[2]['kind']=='BinaryOperator' and loop[2].get('opcode')=='<' and loop[3]['kind']=='CompoundAssignOperator' and loop[3].get('opcode')=='+=','unsupported vector remainder bound',kind='capability_missing')
    require(unwrap(children(loop[2])[0]).get('referencedDecl',{}).get('id')==j['id'] and unwrap(children(loop[3])[0]).get('referencedDecl',{}).get('id')==j['id'],'remainder iterator mismatch',kind='capability_missing')
    for lane,e in enumerate(envs):
        start=integer(children(j)[0],e,lane);limit=integer(children(loop[2])[1],e,lane);step=integer(children(loop[3])[1],e,lane)
        require(step>0 and start>=limit,'nonempty vector remainder requires separate lowering',kind='capability_missing')
    bstmts=children(br[1]);require(len(bstmts)>=2,'vector body missing stores',kind='capability_missing')
    vectors={};values={};store=None
    def vector_access(node,mode):
        node=unwrap(node)
        require(node['kind']=='ArraySubscriptExpr' and len(children(node))==2,'vector access must be subscript',kind='capability_missing')
        base,idx=children(node);base=unwrap(base)
        require(base['kind']=='CXXReinterpretCastExpr' and len(children(base))==1,'vector pointer requires reinterpret cast',kind='capability_missing')
        typ=qual_type(base);require(typ in {'const float4 *','float4 *'} and (mode!='output' or typ=='float4 *'),'vector cast must be float4 pointer',kind='capability_missing')
        raw=unwrap(children(base)[0]);require(raw['kind']=='DeclRefExpr' and raw['referencedDecl']['id'] in bindings,'vector pointer must bind ABI',kind='capability_missing')
        slot=bindings[raw['referencedDecl']['id']];require(abi[slot]['mode']==mode,'vector access direction mismatch',kind='capability_missing')
        indices=tuple(integer(idx,envs[lane],lane) for lane in active)
        require(all(0<=4*v and 4*v+3<abi[slot]['shape'][0] for v in indices),'vector access exceeds view',kind='capability_missing')
        return slot,indices
    def expr(node):
        node=unwrap(node);k=node['kind']
        require(qual_type(node) in {'float','const float'},'vector component requires f32',kind='capability_missing',node_kind=k)
        if k=='MemberExpr':
            key=node.get('name');require(key in 'xyzw' and len(key)==1,'unsupported vector member',kind='capability_missing')
            base=unwrap(children(node)[0]);require(base['kind']=='DeclRefExpr','vector member requires bound local',kind='capability_missing')
            id_=base['referencedDecl']['id'];require((id_,key) in values,'uninitialized vector member',kind='capability_missing')
            return values[(id_,key)]
        if k=='DeclRefExpr':
            id_=node['referencedDecl']['id'];require(id_ in values,'uninitialized float local',kind='capability_missing');return values[id_]
        if k=='FloatingLiteral':return {'op':'literal','value':float(node['value'])}
        if k=='UnaryOperator' and node.get('opcode') in {'+','-'}:
            v=expr(children(node)[0]);return v if node['opcode']=='+' else {'op':'neg','args':[v]}
        if k=='CallExpr':return capture_math(node,expr)
        require(k=='BinaryOperator' and node.get('opcode') in registry.binary and len(children(node))==2,'unsupported vector float operation',kind='capability_missing')
        op=node['opcode'];return {'op':registry.binary[op]['intent'],'spelling':op,'args':[expr(x) for x in children(node)]}
    for s in bstmts:
        if s['kind']=='DeclStmt':
            for d in children(s):
                require(d['kind']=='VarDecl' and qual_type(d)=='float4','unsupported vector declaration',kind='capability_missing')
                if children(d):
                    init=children(d)[0];require(init['kind']=='CXXConstructExpr' and len(children(init))==1,'unsupported vector constructor',kind='capability_missing')
                    slot,indices=vector_access(children(init)[0],'input');vectors[d['id']]=(slot,indices)
                    for c,comp in enumerate('xyzw'):
                        values[(d['id'],comp)]={'op':'vector_read','slot':slot,'indices':indices,'component':c}
            continue
        if s['kind']=='BinaryOperator' and s.get('opcode')=='=':
            lhs,rhs=children(s);lhs=unwrap(lhs)
            require(lhs['kind']=='MemberExpr','vector assignment must address component',kind='capability_missing')
            comp=lhs['name'];require(comp in 'xyzw' and len(comp)==1,'invalid component',kind='capability_missing')
            base=unwrap(children(lhs)[0]);require(base['kind']=='DeclRefExpr','component must address local',kind='capability_missing')
            values[(base['referencedDecl']['id'],comp)]=expr(rhs);continue
        if s['kind']=='CXXOperatorCallExpr':
            ref,args=callee(s);decl=ref['referencedDecl']
            require(decl['name']=='operator=' and len(args)==2 and 'float4 &' in qual_type(decl),'unsupported vector store call',kind='capability_missing')
            slot,indices=vector_access(args[0],'output');src=unwrap(args[1]);require(src['kind']=='DeclRefExpr','vector store requires local',kind='capability_missing')
            require(store is None,'multiple vector stores',kind='capability_missing')
            store=(slot,indices,src['referencedDecl']['id']);continue
        require(False,'unsupported vector body statement',kind='capability_missing',node_kind=s['kind'])
    require(store is not None and store[0]==outs[0],'vector output not stored',kind='capability_missing')
    targets=[4*i+c for i in store[1] for c in range(4)]
    require(len(targets)==n and sorted(targets)==list(range(n)),'vector stores must cover output once',kind='capability_missing')
    def resolve(v,comp):
        if v['op']=='vector_read':
            slot,indices=v['slot'],v['indices']
            source=tuple(4*i+v['component'] for i in indices)
            expected=tuple(4*i+comp for i in store[1])
            require(source==expected and abi[slot]['shape'][0]==n,'vector read mapping differs from output',kind='capability_missing')
            return {'op':'read','slot':slot,'axes':(0,)}
        if 'args' in v:return {**v,'args':[resolve(a,comp) for a in v['args']]}
        return v
    expressions=[]
    for c,comp in enumerate('xyzw'):
        require((store[2],comp) in values,'vector store has uninitialized component',kind='capability_missing')
        expressions.append(resolve(values[(store[2],comp)],c))
    return {'parameters':abi,'shape':(n,),'store':outs[0],
            'expression':{'op':'vector_components','components':expressions}}
