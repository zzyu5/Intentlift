"""Prove integer shared-memory programs by bounded lockstep symbolic execution."""
import itertools
import math
import operator
import re
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type, callee, callee_declaration

ARITH={'+':operator.add,'-':operator.sub,'*':operator.mul,'>>':operator.rshift,'<<':operator.lshift}
CMP={'<':operator.lt,'>':operator.gt,'==':operator.eq,'!=':operator.ne,'<=':operator.le,'>=':operator.ge}
TYPES={'int','unsigned int','long','long long','int64_t','unsigned long','unsigned long long'}

def walk(n):
    if not isinstance(n,dict) or 'kind' not in n:return
    yield n
    for child in children(n):yield from walk(child)

def capture(parsed,context,registry):
    fn,c=parsed['function'],parsed['contract']
    body=next((s for s in children(fn) if s['kind']=='CompoundStmt'),None)
    if body is None:return None
    top=children(body);params=[p for p in children(fn) if p['kind']=='ParmVarDecl'];abi=c['parameters']
    if not (len(top)==2 and top[0]['kind']=='DeclStmt' and top[1]['kind']=='ForStmt'
            and len(params)==len(abi)==2 and [p['mode'] for p in abi]==['output','input']
            and all(p['kind']=='pointer' and p['dtype']=='i32' and len(p['shape'])==2
                    and all(type(x)==int and x>0 for x in p['shape'])
                    and p['name']==d.get('name') and qual_type(d).replace('const ','')=='int *'
                    for p,d in zip(abi,params))
            and c['shared_mem']==0 and len(children(top[0]))==1):return None
    tile=children(top[0])[0];m=re.fullmatch(r'int\[(\d+)\]',qual_type(tile) or '')
    if not (m and any(x['kind']=='CUDASharedAttr' for x in children(tile))
            and len(c['grid'])==len(c['block'])==3 and c['block'][1:]==[1,1]
            and c['grid'][1:]==[1,1]):return None
    length=int(m[1]);grid=c['grid'][0];lanes=c['block'][0]
    require(0<length<=1024 and 0<grid<=1024 and 0<lanes<=1024 and grid*lanes<=65536
            and math.prod(abi[0]['shape'])<=65536,
            'shared integer tile exceeds bounded lockstep proof',kind='capability_missing')
    ids={params[0]['id']:0,params[1]['id']:1}
    def check_int(v,node):
        ty=node.get('type',{}).get('desugaredQualType',qual_type(node))
        if type(v)==int and ty in TYPES:
            lo,hi=(-(1<<31),1<<31) if ty=='int' else ((0,1<<32) if ty=='unsigned int' else (-(1<<63),1<<63))
            require(lo<=v<hi,'integer shared expression exceeds its type',kind='capability_missing',dtype=ty,value=v)
        return v
    def calc(node,e,shared):
        k=node['kind'];parts=children(node)
        if k in {'ImplicitCastExpr','CStyleCastExpr','ParenExpr','ConstantExpr'}:
            require(len(parts)==1 and (k in {'ParenExpr','ConstantExpr'} or node.get('castKind') in
                    {'NoOp','LValueToRValue','ArrayToPointerDecay','IntegralCast'}),
                    'unsupported shared integer cast',kind='capability_missing',cast_kind=node.get('castKind'))
            v=calc(parts[0],e,shared)
            if node.get('castKind')=='IntegralCast' and type(v)==int and qual_type(node)=='unsigned int':v%=1<<32
            return check_int(v,node)
        if k=='IntegerLiteral':return check_int(int(node['value']),node)
        if k=='DeclRefExpr':
            key=node['referencedDecl']['id']
            if key in ids:return ('ptr',ids[key],0)
            if key==tile['id']:return ('ptr','shared',0)
            require(key in e,'uninitialized integer local',kind='capability_missing',node_kind=k)
            return e[key]
        if k=='PseudoObjectExpr':
            refs={x.get('referencedDecl',{}).get('name') for x in walk(node) if x['kind']=='DeclRefExpr'}
            names={x.get('name') for x in walk(node) if x['kind']=='MemberExpr'}
            require(len(refs)==len(names)==1 and next(iter(refs)) in {'blockIdx','threadIdx','gridDim','blockDim'}
                    and next(iter(names)) in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},
                    'unsupported launch coordinate',kind='capability_missing')
            return check_int(e[next(iter(refs))]['xyz'.index(next(iter(names))[-1])],node)
        if k=='ArraySubscriptExpr':
            place=address(node,e,shared)
            if place[0]=='shared':
                require(place[1] in shared,'shared read precedes initialized write',kind='capability_missing',address=place[1])
                return shared[place[1]]
            require(place[0]==1,'only input parameters may be read',kind='capability_missing')
            return ('read',place[1])
        if k=='UnaryOperator' and node.get('opcode') in {'-','+'}:
            a=calc(parts[0],e,shared)
            require(type(a)==int,'unsupported symbolic unary operation',kind='capability_missing')
            return check_int(-a if node['opcode']=='-' else a,node)
        require(k=='BinaryOperator' and len(parts)==2 and node.get('opcode') in ARITH,
                'unsupported shared integer expression',kind='capability_missing',node_kind=k,opcode=node.get('opcode'))
        a,b=(calc(x,e,shared) for x in parts);op=node['opcode']
        if op=='+' and isinstance(a,tuple) and a[0]=='ptr' and type(b)==int:
            return ('ptr',a[1],a[2]+b)
        if op=='+' and isinstance(b,tuple) and b[0]=='ptr' and type(a)==int:
            return ('ptr',b[1],b[2]+a)
        if isinstance(a,tuple) or isinstance(b,tuple):
            require(op=='+' and all(type(v)==int or (isinstance(v,tuple) and v[0] in {'read','add'}) for v in (a,b)),
                    'unsupported symbolic arithmetic',kind='capability_missing')
            return ('add',a,b)
        if op in {'<<','>>'}:require(0<=b<32 and a>=0,'invalid integer shift',kind='capability_missing')
        return check_int(ARITH[op](a,b),node)
    def address(n,e,shared):
        while n['kind'] in {'ImplicitCastExpr','ParenExpr'}:
            require(len(children(n))==1 and (n['kind']=='ParenExpr' or n.get('castKind') in
                    {'NoOp','LValueToRValue','ArrayToPointerDecay'}),'unsupported address cast',kind='capability_missing')
            n=children(n)[0]
        require(n['kind']=='ArraySubscriptExpr' and len(children(n))==2,'expected pointer subscript',kind='capability_missing')
        base,index=children(n);p=calc(base,e,shared);i=calc(index,e,shared)
        require(isinstance(p,tuple) and p[0]=='ptr' and type(i)==int,
                'unsupported shared pointer offset',kind='capability_missing')
        slot,offset=p[1],p[2]+i
        size=length if slot=='shared' else math.prod(abi[slot]['shape'])
        require(0<=offset<size,'shared/global access outside allocation',kind='capability_missing',slot=slot,index=offset)
        return slot,offset
    def reference(node):
        while node['kind'] in {'ImplicitCastExpr','ParenExpr'}:node=children(node)[0]
        require(node['kind']=='DeclRefExpr','expected bound loop or local reference',kind='capability_missing')
        return node['referencedDecl']['id']
    def predicate(node,e,s):
        while node['kind'] in {'ImplicitCastExpr','ParenExpr'}:node=children(node)[0]
        require(node['kind']=='BinaryOperator' and node.get('opcode') in CMP and len(children(node))==2,
                'unsupported shared control predicate',kind='capability_missing')
        a,b=(calc(x,e,s) for x in children(node))
        require(type(a)==type(b)==int,'symbolic shared control predicate',kind='capability_missing')
        return CMP[node['opcode']](a,b)
    def step(node,e,s):
        if node['kind']=='UnaryOperator' and node.get('opcode') in {'++','--'}:
            key=reference(children(node)[0]);e[key]=check_int(e[key]+(1 if node['opcode']=='++' else -1),node)
        elif node['kind']=='CompoundAssignOperator' and node.get('opcode') in {'+=','*=','>>=','<<='}:
            dst,src=children(node);key=reference(dst)
            op=node['opcode'][:-1];e[key]=check_int(ARITH[op](e[key],calc(src,e,s)),dst)
        elif node['kind']=='BinaryOperator' and node.get('opcode')=='=':
            dst,src=children(node);key=reference(dst);e[key]=calc(src,e,s)
        else:require(False,'unsupported shared loop increment',kind='capability_missing',node_kind=node['kind'])
    def execute(stmt,envs,s,output,active):
        k=stmt['kind'];parts=children(stmt)
        if k=='CompoundStmt':
            for child in parts:execute(child,envs,s,output,active)
        elif k=='DeclStmt':
            for d in parts:
                if d['id']==tile['id']:continue
                require(d['kind']=='VarDecl' and len(children(d))==1 and not d.get('storageClass'),
                        'unsupported local declaration',kind='capability_missing')
                for lane in active:envs[lane][d['id']]=calc(children(d)[0],envs[lane],s)
        elif k=='IfStmt':
            require(len(parts)==2,'shared if with else unsupported',kind='capability_missing')
            chosen=[lane for lane in active if predicate(parts[0],envs[lane],s)]
            execute(parts[1],envs,s,output,chosen)
        elif k=='ForStmt':
            require(len(parts)==5 and parts[1]=={} and parts[0]['kind']=='DeclStmt' and
                    len(children(parts[0]))==1,'unsupported shared loop',kind='capability_missing')
            execute(parts[0],envs,s,output,active)
            count=0
            while True:
                chosen=[lane for lane in active if predicate(parts[2],envs[lane],s)]
                if not chosen:break
                require(len(chosen)==len(active),'nonuniform shared-memory loop',kind='capability_missing')
                require(count<2048,'shared loop exceeds bounded execution',kind='capability_missing')
                execute(parts[4],envs,s,output,chosen)
                for lane in chosen:step(parts[3],envs[lane],s)
                count+=1
        elif k=='CallExpr':
            ref,args=callee(stmt);decl=callee_declaration(ref)
            require(decl['name']=='__syncthreads' and qual_type(decl)=='void ()' and not args
                    and len(active)==len(envs), 'unsupported or divergent shared barrier',kind='capability_missing')
        elif k in {'BinaryOperator','CompoundAssignOperator'}:
            require(len(parts)==2 and (stmt.get('opcode')=='=' or stmt.get('opcode')=='+='),
                    'unsupported shared store operation',kind='capability_missing')
            dst,src=parts;writes={};local=[]
            for lane in active:
                e=envs[lane]
                if dst['kind']=='DeclRefExpr':
                    require(stmt['opcode']=='=','unsupported local compound assignment',kind='capability_missing')
                    key=reference(dst);require(key in e,'unknown local target',kind='capability_missing')
                    local.append((lane,key,calc(src,e,s)))
                    continue
                slot,index=address(dst,e,s)
                require(slot in {'shared',0},'write to input',kind='capability_missing')
                value=calc(src,e,s)
                if stmt['opcode']=='+=':
                    require(slot=='shared' and index in s,'compound shared update before initialization',kind='capability_missing')
                    value=('add',s[index],value)
                target=(slot,index)
                require(target not in writes,'racing writes in synchronized shared statement',kind='capability_missing',address=target)
                writes[target]=value
            for lane,key,value in local:envs[lane][key]=value
            for (slot,index),value in writes.items():
                if slot=='shared':s[index]=value
                else:
                    require(index not in output,'output element written more than once',kind='capability_missing',index=index)
                    output[index]=value
        else:require(False,'unsupported shared-memory statement',kind='capability_missing',node_kind=k)
    output={}
    for block in range(grid):
        envs=[{'blockIdx':(block,0,0),'threadIdx':(lane,0,0),
               'gridDim':tuple(c['grid']),'blockDim':tuple(c['block'])} for lane in range(lanes)]
        execute(top[1],envs,{},output,list(range(lanes)))
    shape=abi[0]['shape'];input_shape=abi[1]['shape']
    require(input_shape==shape and len(output)==math.prod(shape) and
            set(output)==set(range(math.prod(shape))),
            'shared-memory output ownership must cover every member exactly once',kind='capability_missing')
    def normalized(value,row):
        if type(value)==int:return value
        if value[0]=='read':
            index=value[1];require(index//input_shape[1]==row,
                    'shared-memory input crosses output row',kind='capability_missing')
            return ('read',index%input_shape[1])
        require(value[0]=='add','unexpected symbolic shared value',kind='capability_missing')
        return ('add',normalized(value[1],row),normalized(value[2],row))
    rows,cols=shape;graph=tuple(normalized(output[col],0) for col in range(cols))
    for row in range(1,rows):
        require(all(normalized(output[row*cols+col],row)==graph[col] for col in range(cols)),
                'shared-memory row schedule differs across launch blocks',kind='capability_missing')
    return {'parameters':abi,'shape':tuple(shape),'store':0,
            'expression':{'op':'shared_integer_graph','values':graph}}
