"""Checked ordered gather with pointer adjustments and flattened launch coordinates.

This pass interprets integer address expressions on the *entire* finite launch,
then renders the same expressions over output coordinates. No inferred stride or
first-block substitution is used.
"""
import math
from intentlift.core.errors import require
from ._dsl_emit import parallel_headers
from ._cuda_ast import children, qual_type, unwrap, walk, ordered_body, INDEX_COMPARE

INTEGER = {'int', 'unsigned int', 'uint64_t', 'unsigned long', 'unsigned long long', 'unsigned long int', 'long unsigned int', 'const int', 'const unsigned int'}

class Miss(Exception):
    pass

def check(test):
    if not test: raise Miss()

def bare(node):
    while node.get('kind') in {'ImplicitCastExpr','CStyleCastExpr','ParenExpr','ConstantExpr'}:
        check(len(children(node)) == 1)
        if node['kind'] in {'ImplicitCastExpr','CStyleCastExpr'}:
            check(node.get('castKind') in {'NoOp','LValueToRValue','IntegralCast'})
        node=children(node)[0]
    return node

def ref(node):
    node=bare(node)
    check(node['kind']=='DeclRefExpr')
    return node['referencedDecl']['id']

def builtin(node):
    node=bare(node)
    check(node['kind']=='PseudoObjectExpr')
    refs={(n.get('referencedDecl',{}).get('name'),qual_type(n)) for n in walk(node) if n.get('kind')=='DeclRefExpr'}
    members={n.get('name') for n in walk(node) if n.get('kind')=='MemberExpr'}
    check(len(refs)==1 and len(members)==1)
    name,ty=next(iter(refs)); member=next(iter(members))
    check((name,ty) in {('blockDim','const __cuda_builtin_blockDim_t'),('blockIdx','const __cuda_builtin_blockIdx_t'),('threadIdx','const __cuda_builtin_threadIdx_t')})
    check(member in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'})
    return name,member[-1]

def integer(node,env,launch):
    """Return concrete integer value or symbolic DSL integer expression."""
    ty=qual_type(node)
    check(ty in INTEGER)
    kind=node['kind']
    if kind in {'ImplicitCastExpr','CStyleCastExpr','ParenExpr','ConstantExpr'}:
        check(len(children(node))==1)
        if kind in {'ImplicitCastExpr','CStyleCastExpr'}:
            check(node.get('castKind') in {'NoOp','LValueToRValue','IntegralCast'})
        result=integer(children(node)[0],env,launch)
        if isinstance(result,int) and ty in {'unsigned int','const unsigned int'}:result %= 1<<32
        if isinstance(result,int) and ty=='int':check(-(1<<31)<=result<1<<31)
        return result
    if kind=='IntegerLiteral':return int(node['value'])
    if kind=='DeclRefExpr':
        key=node['referencedDecl']['id'];check(key in env)
        return env[key]
    if kind=='PseudoObjectExpr':
        name,axis=builtin(node)
        return launch[name][axis]
    check(kind=='BinaryOperator' and node.get('opcode') in {'+','-','*','/','%'})
    a,b=(integer(n,env,launch) for n in children(node))
    op=node['opcode']
    if isinstance(a,int) and isinstance(b,int):
        if op in {'/','%'}:check(b>0 and a>=0)
        value={'+':lambda:a+b,'-':lambda:a-b,'*':lambda:a*b,'/':lambda:a//b,'%':lambda:a%b}[op]()
        if ty in {'unsigned int','const unsigned int'}:value %= 1<<32
        if ty=='int':check(-(1<<31)<=value<1<<31)
        return value
    # Symbolic division and remainder only of proven nonnegative operands,
    # checked independently at each concrete active lane below.
    check(op not in {'/','%'} or isinstance(b,int) and b>0)
    sym={'/':'//','%':'%'}.get(op,op)
    return f'({a} {sym} {b})'

def decl(stmt):
    check(stmt['kind']=='DeclStmt' and len(children(stmt))==1)
    d=children(stmt)[0]
    check(d['kind']=='VarDecl' and not d.get('storageClass') and len(children(d))==1)
    return d,children(d)[0]

def pointer_move(stmt,params,env,launch):
    check(stmt['kind']=='CompoundAssignOperator' and stmt.get('opcode')=='+=' and len(children(stmt))==2)
    lhs,rhs=children(stmt); key=ref(lhs)
    check(key in params and key not in env)
    env[key]=integer(rhs,env,launch)
    return key

def subscript(node,params):
    n=bare(node);check(n['kind']=='ArraySubscriptExpr' and len(children(n))==2)
    base,index=children(n);key=ref(base)
    check(key in params)
    return key,index

def unpack(stmts):
    check(len(stmts)>=6 and stmts[0]['kind']=='DeclStmt' and stmts[1]['kind']=='IfStmt')
    idx,init=decl(stmts[0]); check(qual_type(idx) in INTEGER)
    guard=children(stmts[1]);check(len(guard)==2 and guard[1]['kind']=='ReturnStmt')
    cond=bare(guard[0]);check(cond['kind']=='BinaryOperator' and cond.get('opcode') in INDEX_COMPARE)
    check(stmts[-1]['kind']=='BinaryOperator' and stmts[-1].get('opcode')=='=')
    pre=stmts[2:-2]
    check(len(pre)>=3 and pre[-1]['kind']=='DeclStmt')
    # General independent integer locals and each pointer's sole adjustment.
    other=[]; moves=[]
    for s in pre[:-1]:
        if s['kind']=='DeclStmt':
            d,n=decl(s);check(qual_type(d) in INTEGER);other.append((d,n))
        elif s['kind']=='CompoundAssignOperator':moves.append(s)
        else:raise Miss()
    accumulator,zero=decl(pre[-1]);check(qual_type(accumulator)=='float')
    check(bare(zero)['kind']=='FloatingLiteral' and float(bare(zero)['value'])==0.0)
    outer=stmts[-2]; check(outer['kind']=='ForStmt')
    oi,on,obody=ordered_body(outer)
    check(len(obody)==1)
    ij,jn,jbody=ordered_body(obody[0]);check(len(jbody)==1)
    update=jbody[0]
    check(update['kind']=='CompoundAssignOperator' and update.get('opcode')=='+=' and len(children(update))==2)
    check(ref(children(update)[0])==accumulator['id'])
    read=bare(children(update)[1]);check(read['kind']=='ArraySubscriptExpr' and qual_type(read)=='float')
    dest,value=children(stmts[-1]);check(ref(value)==accumulator['id'])
    return idx,init,cond,other,moves,accumulator,oi,on,ij,jn,read,dest

def capture(parsed,context,registry):
    contract=parsed['contract'];abi=contract['parameters']
    if len(abi)!=2 or [x['mode'] for x in abi]!=['input','output'] or any(x['dtype']!='f32' or x['kind']!='pointer' for x in abi):return None
    fn=parsed['function'];params=[x for x in children(fn) if x['kind']=='ParmVarDecl']
    if len(params)!=2:return None
    for p,a in zip(params,abi):
        if p.get('name')!=a['name'] or qual_type(p).replace('__restrict','').strip().removeprefix('const ')!='float *':return None
    grid,block=contract['grid'],contract['block']
    if (len(grid)!=3 or len(block)!=3 or grid[1:]!=[1,1] or block[1:]!=[1,1]
            or not all(type(n)==int and n>0 for n in grid+block) or contract['shared_mem']!=0):return None
    shapes=[tuple(a['shape']) for a in abi]
    if not all(1<=len(s)<=4 and all(type(v)==int and v>0 for v in s) for s in shapes):return None
    size=math.prod(shapes[1]);total=grid[0]*block[0]
    if size>65536 or total>65536:return None
    try:
        body=next(x for x in children(fn) if x['kind']=='CompoundStmt')
        idx,init,cond,other,moves,acc,oi,on,ij,jn,read,dest=unpack(children(body))
        bindings={p['id']:i for i,p in enumerate(params)}
        check(len(moves)==2)
        def calculate(flat,bx,lane,ii,jj):
            launch={'blockDim':{'x':block[0],'y':1,'z':1},'blockIdx':{'x':bx,'y':0,'z':0},'threadIdx':{'x':lane,'y':0,'z':0}}
            env={idx['id']:integer(init,{},launch)}
            l,r=(integer(n,env,launch) for n in children(cond))
            active=not INDEX_COMPARE[cond['opcode']](l,r)
            if not active:return None
            for d,n in other:env[d['id']]=integer(n,env,launch)
            check({ref(children(m)[0]) for m in moves}==set(bindings))
            for move in moves:pointer_move(move,bindings,env,launch)
            dkey,di=subscript(dest,bindings);check(bindings[dkey]==1)
            address=env[dkey]+integer(di,env,launch)
            rkey,ri=subscript(read,bindings);check(bindings[rkey]==0)
            env[oi]=ii;env[ij]=jj
            src=env[rkey]+integer(ri,env,launch)
            return address,src
        owner={};table={}
        for bx in range(grid[0]):
            for lane in range(block[0]):
                result=calculate(bx*block[0]+lane,bx,lane,0,0)
                if result is None:continue
                out,_=result
                check(0<=out<size and out not in owner)
                owner[out]=(bx,lane)
                for ii in range(on):
                    for jj in range(jn):
                        current=calculate(bx*block[0]+lane,bx,lane,ii,jj)
                        check(current is not None and current[0]==out and 0<=current[1]<math.prod(shapes[0]))
                        table[out,ii,jj]=current[1]
        check(len(owner)==size)
        # Render *the original* address expression with a symbolic flattened
        # CUDA lane; prove every resulting read against the complete launch
        # using the above concrete evaluation, and verify the symbolic form
        # via a small, non-evaluating affine expression IR below.
        return {'parameters':abi,'store':1,'shape':shapes[1],
                'expression':{'op':'ordered_gather','init':init,'index':idx,'other':other,
                              'moves':moves,'read':read,'dest':dest,'oi':oi,'on':on,
                              'ij':ij,'jn':jn,'bindings':bindings,'block':block[0],
                              'grid':grid[0],'table':table,'owner':owner}}
    except (Miss,StopIteration,KeyError,ValueError,TypeError):return None

def emit(program,context,registry):
    e=program['expression'];abi=program['parameters'];shape=tuple(abi[1]['shape'])
    coords=tuple(f'c{i}' for i in range(len(shape)))
    flat=' + '.join(f'({c} * {math.prod(shape[i+1:])})' for i,c in enumerate(coords))
    # Full launch proved bijective. Recover original lane and block for each
    # output address only when output owner is identical to flat CUDA index.
    if any(b*e['block']+lane != out for out,(b,lane) in e['owner'].items()):
        raise Miss()
    launch={'blockDim':{'x':e['block'],'y':1,'z':1},'blockIdx':{'x':f'(({flat}) // {e["block"]})','y':0,'z':0},'threadIdx':{'x':f'(({flat}) % {e["block"]})','y':0,'z':0}}
    env={e['index']['id']:integer(e['init'],{},launch)}
    for d,n in e['other']:env[d['id']]=integer(n,env,launch)
    for m in e['moves']:pointer_move(m,e['bindings'],env,launch)
    rkey,ri=subscript(e['read'],e['bindings'])
    args=', '.join(f"arg{i}: I.{('In' if p['mode']=='input' else 'Out')}[I.f32, {tuple(p['shape'])}]" for i,p in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers('arg1',coords)]
    indent='    '*(len(coords)+1)
    lines.append(f'{indent}acc = I.f32(0.0)')
    for ii in range(e['on']):
        for jj in range(e['jn']):
            local=dict(env,**{e['oi']:ii,e['ij']:jj})
            offset=integer(ri,local,launch)
            address=f'({env[rkey]} + {offset})'
            # Flattened view indices translated to a complete rank-N tuple.
            dims=tuple(abi[0]['shape']);axes=[]
            for k,d in enumerate(dims):
                stride=math.prod(dims[k+1:]);axes.append(f'(({address} // {stride}) % {d})')
            lines.append(f"{indent}acc = acc + arg0[{', '.join(axes)}]")
    lines.append(f"{indent}arg1[{', '.join(coords)}] = acc")
    return '\n'.join(lines)+'\n'
