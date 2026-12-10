"""Prove scalar ownership for a vector prefix followed by an independent scalar tail."""
import itertools
import math
import operator
from intentlift.core.errors import require
from ._cuda_ast import children, unwrap, qual_type, callee, callee_declaration
from ._cuda_math import capture_math

TYPES={'int':(-(1<<31),1<<31),'unsigned int':(0,1<<32),'uint64_t':(0,1<<64),'unsigned long':(0,1<<64),'unsigned long long':(0,1<<64),'size_t':(0,1<<64)}
OPS={'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.floordiv}

def walk(n):
    yield n
    for c in children(n):yield from walk(c)

def capture(parsed,context,registry):
    fn=parsed['function']; contract=parsed['contract']; abi=contract['parameters']
    body=next((x for x in children(fn) if x['kind']=='CompoundStmt'),None)
    if body is None:return None
    ss=children(body)
    if len(ss)!=4 or [s['kind'] for s in ss]!=['DeclStmt','DeclStmt','IfStmt','ForStmt']:return None
    params=[x for x in children(fn) if x['kind']=='ParmVarDecl']
    if len(abi)!=len(params) or len(abi)<2:return None
    if any(p['dtype']!='f32' or len(p['shape'])!=1 or p['mode'] not in {'input','output'} or
           qual_type(d).replace('const ','').replace('__restrict ','').strip()!='float *' or
           (p['mode']=='output' and qual_type(d).startswith('const ')) or p['name']!=d['name']
           for p,d in zip(abi,params)):return None
    outs=[i for i,p in enumerate(abi) if p['mode']=='output']
    if len(outs)!=1:return None
    n=abi[outs[0]]['shape'][0];grid=contract['grid'];block=contract['block']
    if not (isinstance(n,int) and 0<n<=1048576 and len(grid)==len(block)==3 and
            all(isinstance(v,int) and 0<v<=1024 for v in grid+block) and
            block[1:]==[1,1] and math.prod(grid)*block[0]<=1048576 and contract['shared_mem']==0):return None
    bindings={d['id']:i for i,d in enumerate(params)}
    def integer(node,env):
        k=node['kind'];typ=qual_type(node)
        if k in {'ParenExpr','ConstantExpr','ImplicitCastExpr','CStyleCastExpr'}:
            require(len(children(node))==1 and (k in {'ParenExpr','ConstantExpr'} or node.get('castKind') in {'NoOp','LValueToRValue','IntegralCast'}),'unsupported mixed index cast',kind='capability_missing',node_kind=k,cast_kind=node.get('castKind'))
            v=integer(children(node)[0],env)
            if k in {'ImplicitCastExpr','CStyleCastExpr'} and node.get('castKind')=='IntegralCast' and typ in TYPES and TYPES[typ][0]==0:v%=TYPES[typ][1]
        elif k=='IntegerLiteral':v=int(node['value'])
        elif k=='DeclRefExpr':
            key=node['referencedDecl']['id'];require(key in env,'unbound mixed integer',kind='capability_missing');v=env[key]
        elif k=='PseudoObjectExpr':
            refs={x.get('referencedDecl',{}).get('name') for x in walk(node) if x['kind']=='DeclRefExpr'}
            members={x.get('name') for x in walk(node) if x['kind']=='MemberExpr'}
            require(len(refs)==len(members)==1 and next(iter(refs)) in {'blockIdx','blockDim','threadIdx','gridDim'} and next(iter(members)) in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'unsupported mixed launch coordinate',kind='capability_missing')
            v=env[next(iter(refs))]['xyz'.index(next(iter(members))[-1])]
        elif k=='BinaryOperator' and node.get('opcode') in OPS and len(children(node))==2:
            a,b=(integer(c,env) for c in children(node));op=node['opcode']
            require(op!='/' or b>0,'unsupported mixed division',kind='capability_missing')
            v=OPS[op](a,b)
        else:require(False,'unsupported mixed integer operation',kind='capability_missing',node_kind=k)
        require(typ in TYPES and TYPES[typ][0]<=v<TYPES[typ][1],'mixed integer out of range',kind='capability_missing',node_kind=k,dtype=typ)
        return v
    locals_=[]
    for stmt in ss[:2]:
        if len(children(stmt))!=1:return None
        d=children(stmt)[0]
        if d['kind']!='VarDecl' or qual_type(d) not in TYPES or len(children(d))!=1:return None
        locals_.append(d)
    br=children(ss[2]);loop=children(ss[3])
    if len(br)!=2 or br[1]['kind']!='CompoundStmt' or len(loop)!=5 or loop[0]['kind']!='DeclStmt' or loop[1]!={} or len(children(loop[0]))!=1:return None
    guard=unwrap(br[0]);j=children(loop[0])[0]
    if guard['kind']!='BinaryOperator' or guard.get('opcode')!='<' or j['kind']!='VarDecl' or qual_type(j) not in TYPES or len(children(j))!=1:return None
    cond,step,lbody=loop[2:]
    if cond['kind']!='BinaryOperator' or cond.get('opcode')!='<' or step['kind']!='CompoundAssignOperator' or step.get('opcode')!='+=' or lbody['kind']!='CompoundStmt':return None
    def is_ref(node,d):
        node=unwrap(node);return node['kind']=='DeclRefExpr' and node['referencedDecl']['id']==d['id']
    require(is_ref(children(cond)[0],j) and is_ref(children(step)[0],j),'mixed loop iterator mismatch',kind='capability_missing')
    vectors=[];tail=[]
    for block_id in itertools.product(*(range(g) for g in grid)):
        for lane in range(block[0]):
            env={'blockIdx':block_id,'threadIdx':(lane,0,0),'blockDim':tuple(block),'gridDim':tuple(grid)}
            for d in locals_:env[d['id']]=integer(children(d)[0],env)
            if integer(children(guard)[0],env)<integer(children(guard)[1],env):vectors.append(dict(env))
            pos=integer(children(j)[0],env);limit=integer(children(cond)[1],env);stride=integer(children(step)[1],env)
            require(stride>0,'mixed loop stride must be positive',kind='capability_missing')
            while pos<limit:
                require(len(tail)<n,'mixed tail exceeds bounded output',kind='capability_missing')
                env[j['id']]=pos;tail.append(dict(env));pos+=stride
                require(pos<TYPES[qual_type(j)][1],'mixed loop index overflow',kind='capability_missing')
    def access(node,env,mode,vector=False):
        node=unwrap(node)
        require(node['kind']=='ArraySubscriptExpr' and len(children(node))==2,'mixed access must be subscript',kind='capability_missing')
        base,idx=children(node);base=unwrap(base)
        if vector:
            require(base['kind']=='CXXReinterpretCastExpr' and len(children(base))==1 and qual_type(base)==('const float4 *' if mode=='input' else 'float4 *'),'mixed vector cast must preserve f32x4',kind='capability_missing')
            base=unwrap(children(base)[0])
        require(base['kind']=='DeclRefExpr' and base['referencedDecl']['id'] in bindings,'mixed pointer must bind ABI',kind='capability_missing')
        slot=bindings[base['referencedDecl']['id']]
        require(abi[slot]['mode']==mode,'mixed access direction mismatch',kind='capability_missing')
        index=integer(idx,env)
        require(0<=index*(4 if vector else 1) and index*(4 if vector else 1)+(3 if vector else 0)<abi[slot]['shape'][0],'mixed access outside view',kind='capability_missing')
        return slot,index
    bstmts=children(br[1]);lstmts=children(lbody)
    require(len(bstmts)>=2 and len(lstmts)==2,'mixed bodies must have one scalar tail assignment',kind='capability_missing')
    values={};store=None
    def expression(node):
        node=unwrap(node);k=node['kind']
        require(qual_type(node) in {'float','const float'},'mixed value must be f32',kind='capability_missing',node_kind=k)
        if k=='MemberExpr':
            comp=node.get('name');base=unwrap(children(node)[0]);require(comp in 'xyzw' and len(comp)==1 and base['kind']=='DeclRefExpr' and (base['referencedDecl']['id'],comp) in values,'mixed vector member uninitialized',kind='capability_missing')
            return values[(base['referencedDecl']['id'],comp)]
        if k=='DeclRefExpr':
            key=node['referencedDecl']['id'];require(key in values,'mixed scalar local uninitialized',kind='capability_missing');return values[key]
        if k=='ArraySubscriptExpr':
            reads=[access(node,e,'input') for e in tail]
            require(reads and len({slot for slot,_ in reads})==1,'inconsistent mixed scalar read binding',kind='capability_missing')
            return {'op':'mapped_read','slot':reads[0][0],'indices':tuple(i for _,i in reads)}
        if k=='FloatingLiteral':return {'op':'literal','value':float(node['value'])}
        if k=='UnaryOperator' and node.get('opcode') in {'+','-'}:
            v=expression(children(node)[0]);return v if node['opcode']=='+' else {'op':'neg','args':[v]}
        if k=='CallExpr':return capture_math(node,expression)
        require(k=='BinaryOperator' and node.get('opcode') in registry.binary and len(children(node))==2,'unsupported mixed floating operation',kind='capability_missing',node_kind=k)
        op=node['opcode'];return {'op':registry.binary[op]['intent'],'spelling':op,'args':[expression(c) for c in children(node)]}
    for s in bstmts:
        if s['kind']=='DeclStmt':
            for d in children(s):
                require(d['kind']=='VarDecl' and qual_type(d)=='float4','unsupported mixed vector local',kind='capability_missing')
                if children(d):
                    init=children(d)[0]
                    while init['kind'] in {'ImplicitCastExpr','ExprWithCleanups','MaterializeTemporaryExpr','CXXBindTemporaryExpr'} and len(children(init))==1:init=children(init)[0]
                    require(init['kind']=='CXXConstructExpr' and len(children(init))==1,'unsupported mixed vector constructor',kind='capability_missing')
                    source=children(init)[0]
                    while source['kind'] in {'ImplicitCastExpr','MaterializeTemporaryExpr','CXXBindTemporaryExpr'} and len(children(source))==1:source=children(source)[0]
                    reads=[access(source,e,'input',True) for e in vectors]
                    require(len({slot for slot,_ in reads})==1,'inconsistent mixed vector source',kind='capability_missing')
                    for c,comp in enumerate('xyzw'):values[(d['id'],comp)]={'op':'mapped_read','slot':reads[0][0],'indices':tuple(4*i+c for _,i in reads)}
                else:require(d.get('init') is None,'unsupported mixed uninitialized vector',kind='capability_missing')
            continue
        if s['kind']=='BinaryOperator' and s.get('opcode')=='=':
            lhs,rhs=children(s);lhs=unwrap(lhs);require(lhs['kind']=='MemberExpr' and lhs.get('name') in 'xyzw','mixed component assignment required',kind='capability_missing')
            base=unwrap(children(lhs)[0]);require(base['kind']=='DeclRefExpr','mixed component local required',kind='capability_missing')
            values[(base['referencedDecl']['id'],lhs['name'])]=expression(rhs);continue
        if s['kind']=='CXXOperatorCallExpr':
            ref,args=callee(s);decl=callee_declaration(ref)
            require(decl['name']=='operator=' and len(args)==2 and 'float4 &' in qual_type(decl) and store is None,'mixed vector single assignment required',kind='capability_missing')
            dest=[access(args[0],e,'output',True) for e in vectors];src=unwrap(args[1]);require(src['kind']=='DeclRefExpr' and all(slot==outs[0] for slot,_ in dest),'mixed output must bind vector local',kind='capability_missing')
            store=(tuple(i for _,i in dest),src['referencedDecl']['id']);continue
        require(False,'unsupported mixed vector statement',kind='capability_missing',node_kind=s['kind'])
    require(store is not None,'mixed vector output missing',kind='capability_missing')
    vtargets=tuple(4*i+c for i in store[0] for c in range(4))
    scalar=children(lstmts[0])
    require(lstmts[0]['kind']=='DeclStmt' and len(scalar)==1 and scalar[0]['kind']=='VarDecl' and qual_type(scalar[0])=='float' and len(children(scalar[0]))==1,'mixed tail local must be initialized f32',kind='capability_missing')
    scalar_decl=scalar[0]
    readnode=unwrap(children(scalar_decl)[0]);require(readnode['kind']=='ArraySubscriptExpr','mixed scalar input must read ABI',kind='capability_missing')
    sreads=[access(readnode,e,'input') for e in tail]
    require(len({slot for slot,_ in sreads})==1,'mixed tail input inconsistent',kind='capability_missing')
    values[scalar_decl['id']]={'op':'mapped_read','slot':sreads[0][0],'indices':tuple(i for _,i in sreads)}
    update=lstmts[1];require(update['kind']=='BinaryOperator' and update.get('opcode')=='=','mixed tail requires assignment',kind='capability_missing')
    dst,rhs=children(update);starget=[access(dst,e,'output') for e in tail]
    require(all(slot==outs[0] for slot,_ in starget),'mixed tail output mismatch',kind='capability_missing')
    starget=tuple(i for _,i in starget)
    targets=vtargets+starget
    require(len(targets)==n and sorted(targets)==list(range(n)),'mixed stores must cover every output exactly once',kind='capability_missing')
    require(vtargets==tuple(range(len(vtargets))) and starget==tuple(range(len(vtargets),n)),'mixed vector prefix and scalar suffix must be ordered',kind='capability_missing')
    def resolve(v,expected):
        if v['op']=='mapped_read':
            require(v['indices']==expected and abi[v['slot']]['shape'][0]==n,'mixed read does not match output over full launch',kind='capability_missing',slot=v['slot'],expected=expected[:5],actual=v['indices'][:5])
            return {'op':'read','slot':v['slot'],'axes':(0,)}
        if 'args' in v:return {**v,'args':[resolve(a,expected) for a in v['args']]}
        return v
    components=[]
    for c,comp in enumerate('xyzw'):
        require((store[1],comp) in values,'mixed vector store uninitialized',kind='capability_missing')
        components.append(resolve(values[(store[1],comp)],tuple(4*i+c for i in store[0])))
    tail_expr=resolve(expression(rhs),starget)
    return {'parameters':abi,'shape':(n,),'store':outs[0], 'expression':{'op':'mixed_vector_tail','components':components,'tail':tail_expr,'cutoff':len(vtargets)}}
