"""Prove a single-block f32 shared-memory dot reduction."""
from intentlift.core.errors import require
from ._cuda_ast import children, walk, qual_type

def capture(parsed):
    fn,c=parsed['function'],parsed['contract']
    body=next(x for x in children(fn) if x['kind']=='CompoundStmt'); ss=children(body)
    tiles=[x for x in walk(body) if x['kind']=='VarDecl' and any(y['kind']=='CUDASharedAttr' for y in children(x))]
    if len(tiles)!=1 or not (qual_type(tiles[0]) or '').startswith('float['):return None
    tile=tiles[0]; abi=c['parameters']; args=[x for x in children(fn) if x['kind']=='ParmVarDecl']
    require(len(abi)==len(args)==3 and [p['mode'] for p in abi]==['input','input','output']
            and all(p['dtype']=='f32' and len(p['shape'])==1 and p['name']==a['name']
                    and qual_type(a).replace('const ','')=='float *' for p,a in zip(abi,args))
            and all(qual_type(a).startswith('const ') for a in args[:2]),'dot requires f32 input/input/output ABI')
    n=abi[0]['shape'][0]; lanes=c['block'][0]
    require(abi[1]['shape']==[n] and abi[2]['shape']==[1] and 0<n<=4096
            and c['grid']==[1,1,1] and c['block']==[lanes,1,1] and 0<lanes<=1024
            and lanes&(lanes-1)==0 and c['shared_mem']==0 and qual_type(tile)==f'float[{lanes}]',
            'dot launch or shared extent mismatch')
    def un(n):
        while n['kind'] in {'ImplicitCastExpr','ParenExpr','ConstantExpr'}:
            require(len(children(n))==1 and (n['kind']!='ImplicitCastExpr' or n.get('castKind') in
                    {'NoOp','LValueToRValue','IntegralCast','ArrayToPointerDecay'}),'unsupported dot cast')
            n=children(n)[0]
        return n
    def ref(n,d):
        n=un(n);return n['kind']=='DeclRefExpr' and n['referencedDecl']['id']==d['id']
    def decl(n):
        require(n['kind']=='DeclStmt' and len(children(n))==1,'dot needs a single declaration')
        return children(n)[0]
    def pair(n,kind,op):
        require(n['kind']==kind and n.get('opcode')==op and len(children(n))==2,'dot unexpected operator')
        return children(n)
    def member(n,d):
        n=un(n)
        require(n['kind']=='ArraySubscriptExpr','dot needs direct member')
        base,index=children(n);require(ref(base,d),'dot member base mismatch')
        return index
    def loop(n):
        p=children(n);require(n['kind']=='ForStmt' and len(p)==5 and p[1]=={},'dot loop mismatch')
        iv=decl(p[0]);require(len(children(iv))==1,'dot loop needs initializer')
        return iv,p[2],p[3],p[4]
    def calc(n,env):
        n=un(n);k=n['kind']
        if k=='IntegerLiteral':return int(n['value'])
        if k=='DeclRefExpr':
            key=n['referencedDecl']['id'];require(key in env,'unbound dot local');return env[key]
        if k=='PseudoObjectExpr':
            refs={x.get('referencedDecl',{}).get('name') for x in walk(n) if x['kind']=='DeclRefExpr'}
            mem={x.get('name') for x in walk(n) if x['kind']=='MemberExpr'}
            require(len(refs)==len(mem)==1 and next(iter(refs)) in {'threadIdx','blockIdx','gridDim','blockDim'}
                    and next(iter(mem))=='__fetch_builtin_x','dot requires x-axis launch')
            return env[next(iter(refs))]
        require(k=='BinaryOperator' and n.get('opcode') in {'+','*','/'} and len(children(n))==2,
                'dot index expression unsupported')
        a,b=(calc(x,env) for x in children(n));op=n['opcode']
        require(b!=0 or op!='/','zero dot divisor')
        return {'+':lambda:a+b,'*':lambda:a*b,'/':lambda:a//b}[op]()
    require(len(ss)==8,'dot statements mismatch')
    require(decl(ss[0])['id']==tile['id'],'dot tile must be first declaration')
    local,iterator,size=decl(ss[1]),decl(ss[2]),decl(ss[3])
    init_dst,init_value=pair(ss[4],'BinaryOperator','=')
    require(un(init_value)['kind'] in {'InitListExpr','ImplicitValueInitExpr','CXXConstructExpr'} and
            not children(un(init_value)),'dot shared initializer must be zero')
    iv,condition,step,update=loop(ss[5])
    lhs,bound=pair(condition,'BinaryOperator','<');step_dst,stride=pair(step,'CompoundAssignOperator','+=')
    require(ref(lhs,iv) and ref(step_dst,iv),'dot data iterator mismatch')
    if update['kind']=='CompoundStmt':
        require(len(children(update))==1,'dot data effects mismatch');update=children(update)[0]
    dst,product=pair(update,'CompoundAssignOperator','+=')
    product=un(product);a,b=pair(product,'BinaryOperator','*')
    require(qual_type(product)=='float','dot product must be f32')
    offset,condition2,step2,tree=loop(ss[6])
    lhs2,limit=pair(condition2,'BinaryOperator','>');step_dst2,divisor=pair(step2,'CompoundAssignOperator','/=')
    require(ref(lhs2,offset) and ref(step_dst2,offset) and tree['kind']=='CompoundStmt' and len(children(tree))==2,
            'dot halving tree mismatch')
    barrier,branch=children(tree)
    require(barrier['kind']=='CallExpr' and any(x.get('referencedDecl',{}).get('name')=='__syncthreads' for x in walk(barrier))
            and branch['kind']=='IfStmt' and len(children(branch))==2,'dot tree needs barrier before branch')
    test,then=children(branch)
    test_l,test_r=pair(test,'BinaryOperator','<')
    if then['kind']=='CompoundStmt':
        require(len(children(then))==1,'dot tree effects mismatch');then=children(then)[0]
    td,ts=pair(then,'CompoundAssignOperator','+=')
    require(ss[7]['kind']=='IfStmt' and len(children(ss[7]))==2,'dot final guard mismatch')
    final_cond,final_body=children(ss[7]);fl,fr=pair(final_cond,'BinaryOperator','==')
    if final_body['kind']=='CompoundStmt':
        require(len(children(final_body))==1,'dot output effects mismatch');final_body=children(final_body)[0]
    output,source=pair(final_body,'BinaryOperator','=')
    sources=[]; offsets=None
    for lane in range(lanes):
        env={'threadIdx':lane,'blockIdx':0,'blockDim':lanes,'gridDim':1}
        for d in (local,iterator,size):
            require(len(children(d))==1,'uninitialized dot local')
            env[d['id']]=calc(children(d)[0],env)
        require(calc(member(init_dst,tile),env)==lane,'dot zero initialization must own its lane')
        pos=calc(children(iv)[0],env);end=calc(bound,env);inc=calc(stride,env)
        require(0<=pos<=4096 and 0<=end<=4096 and 0<inc<=4096,'dot data loop unbounded')
        reads=[]
        while pos<end:
            env[iv['id']]=pos
            require(calc(member(dst,tile),env)==lane and calc(member(a,args[0]),env)==pos
                    and calc(member(b,args[1]),env)==pos and 0<=pos<n,'dot input ownership mismatch')
            reads.append(pos);pos+=inc
        sources.append(tuple(reads))
        off=calc(children(offset)[0],env);stages=[]
        while off>calc(limit,env):
            require(0<off<=lanes,'dot tree offset out of bounds')
            env[offset['id']]=off
            if calc(test_l,env)<calc(test_r,env):
                require(calc(member(td,tile),env)==lane and calc(member(ts,tile),env)==lane+off
                        and lane+off<lanes,'dot tree source mismatch')
            stages.append(off);div=calc(divisor,env)
            require(div>1 and off%div==0,'dot tree offset must decrease exactly');off//=div
        require(offsets is None or stages==offsets,'dot tree stages differ across lanes');offsets=stages
        writer=calc(fl,env)==calc(fr,env)
        require(writer==(lane==0),'dot output writer must be root only')
        if writer:require(calc(member(output,args[2]),env)==0 and calc(member(source,tile),env)==0,
                          'dot output must read root')
    require(sorted(x for row in sources for x in row)==list(range(n)) and offsets==
            [lanes//(2**j) for j in range(1,lanes.bit_length())], 'dot input coverage or tree schedule mismatch')
    return {'parameters':abi,'shape':(1,),'store':2,
            'expression':{'op':'shared_dot','a':0,'b':1,'lanes':lanes,'sources':sources,'offsets':offsets}}
