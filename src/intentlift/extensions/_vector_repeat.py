"""Finite-launch proof for scalar reads and width-two vector scatter."""
import math
from ._cuda_ast import children, qual_type, callee, callee_declaration, INDEX_COMPARE
from ._ordered_gather import integer, bare, decl, ref, Miss, check
from ._dsl_emit import parallel_headers


def strip(n):
    while n.get('kind') in {'ImplicitCastExpr','ParenExpr','MaterializeTemporaryExpr','ExprWithCleanups','CStyleCastExpr'}:
        check(len(children(n))==1)
        if n['kind'] in {'ImplicitCastExpr','CStyleCastExpr'}:check(n.get('castKind') in {'NoOp','LValueToRValue','IntegralCast','BitCast'})
        n=children(n)[0]
    return n

def pointer(n,env,launch,params):
    n=strip(n)
    if n['kind']=='DeclRefExpr':
        key=n['referencedDecl']['id'];check(key in env)
        return env[key]
    check(n['kind']=='BinaryOperator' and n.get('opcode')=='+')
    lhs,rhs=children(n);slot,offset=pointer(lhs,env,launch,params)
    return slot,offset+integer(rhs,env,launch)

def scalar_read(n,env,launch,params):
    n=strip(n);check(n['kind']=='ArraySubscriptExpr' and qual_type(n) in {'float','const float'})
    base,index=children(n);slot,offset=pointer(base,env,launch,params);check(slot==0)
    return offset+integer(index,env,launch)

def vector_store(n,env,launch,params,scalar):
    n=strip(n);check(n['kind']=='CXXOperatorCallExpr')
    call,args=callee(n);d=callee_declaration(call)
    check(d['name']=='operator=' and len(args)==2 and qual_type(n)=='float2')
    lhs,rhs=args;lhs=strip(lhs);check(lhs['kind']=='ArraySubscriptExpr' and qual_type(lhs)=='float2')
    base,index=children(lhs)
    check(base['kind']=='CXXReinterpretCastExpr' and len(children(base))==1 and qual_type(base).replace(' ','')=='float2*')
    slot,offset=pointer(children(base)[0],env,launch,params)
    check(slot==1 and offset%2==0)
    offset+=2*integer(index,env,launch)
    rhs=strip(rhs);check(rhs['kind']=='CallExpr')
    func,values=callee(rhs);fd=callee_declaration(func)
    check(fd['name']=='make_float2' and qual_type(fd)=='float2 (float, float)' and len(values)==2)
    check(all(qual_type(v)=='float' and ref(strip(v))==scalar for v in values))
    return [(offset,env[scalar]),(offset+1,env[scalar])]

def capture(parsed,context,registry):
    abi=parsed['contract']['parameters']
    if len(abi)!=2 or [p.get('mode') for p in abi]!=['input','output'] or any(p.get('dtype')!='f32' or p.get('kind')!='pointer' for p in abi):return None
    fn=parsed['function'];params=[n for n in children(fn) if n.get('kind')=='ParmVarDecl']
    if len(params)!=2 or any(p.get('name')!=a['name'] or qual_type(p).replace('__restrict','').strip().removeprefix('const ')!='float *' for p,a in zip(params,abi)):return None
    contract=parsed['contract'];grid=contract['grid'];block=contract['block']
    if len(grid)!=3 or len(block)!=3 or any(type(v)!=int or v<=0 for v in grid+block) or contract['shared_mem']!=0:return None
    shapes=[tuple(a['shape']) for a in abi]
    if any(not 1<=len(s)<=4 or any(type(d)!=int or d<=0 for d in s) for s in shapes):return None
    insize,outsize=map(math.prod,shapes)
    if math.prod(grid)*math.prod(block)>65536 or outsize>65536:return None
    try:
        stmts=children(next(n for n in children(fn) if n['kind']=='CompoundStmt'))
        check(len(stmts)>=6 and stmts[-1]['kind']=='ExprWithCleanups')
        declarations=[];guard=None;stores=[]
        for stmt in stmts:
            if stmt['kind']=='DeclStmt':
                d,init=decl(stmt);declarations.append((d,init))
            elif stmt['kind']=='IfStmt':
                check(guard is None and not stores)
                parts=children(stmt);check(len(parts)==2 and parts[1]['kind']=='ReturnStmt');guard=parts[0]
            else:check(guard is not None);stores.append(stmt)
        check(guard is not None and stores and all(s['kind']=='ExprWithCleanups' for s in stores))
        params_by_id={p['id']:(i,0) for i,p in enumerate(params)};mapping={}
        for bx in range(grid[0]):
            for by in range(grid[1]):
                for bz in range(grid[2]):
                    for tx in range(block[0]):
                        for ty in range(block[1]):
                            for tz in range(block[2]):
                                launch={'blockDim':dict(zip('xyz',block)),'blockIdx':dict(zip('xyz',(bx,by,bz))),'threadIdx':dict(zip('xyz',(tx,ty,tz)))}
                                env=dict(params_by_id)
                                for d,init in declarations:
                                    dtype=qual_type(d)
                                    if dtype in {'int','unsigned int','uint64_t','unsigned long','unsigned long long','unsigned long int','long unsigned int','const int','const unsigned int'}:env[d['id']]=integer(init,env,launch)
                                    elif dtype.replace(' ','')=='float*':env[d['id']]=pointer(init,env,launch,params_by_id)
                                    elif dtype=='float':env[d['id']]=scalar_read(init,env,launch,params_by_id)
                                    else:raise Miss()
                                def condition(n):
                                    n=bare(n)
                                    if n['kind']=='BinaryOperator' and n.get('opcode') in {'||','&&'}:
                                        a,b=children(n);return (condition(a) or condition(b)) if n['opcode']=='||' else (condition(a) and condition(b))
                                    check(n['kind']=='BinaryOperator' and n.get('opcode') in INDEX_COMPARE)
                                    a,b=children(n);return INDEX_COMPARE[n['opcode']](integer(a,env,launch),integer(b,env,launch))
                                if condition(guard):continue
                                scalar=[d['id'] for d,_ in declarations if qual_type(d)=='float']
                                check(len(scalar)==1 and 0<=env[scalar[0]]<insize)
                                for stmt in stores:
                                    for address,source in vector_store(stmt,env,launch,params_by_id,scalar[0]):
                                        check(0<=address<outsize and address not in mapping)
                                        mapping[address]=source
        check(len(mapping)==outsize and len(shapes[0])==len(shapes[1]))
        factors=[]
        for a,b in zip(*shapes):check(b%a==0);factors.append(b//a)
        for address,source in mapping.items():
            rem=address;expected=0
            for axis,dim in enumerate(shapes[1]):
                stride=math.prod(shapes[1][axis+1:]);coord=rem//stride;rem%=stride
                expected+=(coord//factors[axis])*math.prod(shapes[0][axis+1:])
            check(source==expected)
        return {'parameters':abi,'store':1,'shape':shapes[1],'expression':{'op':'proven_repeat_scatter','factors':factors}}
    except (Miss,StopIteration,KeyError,TypeError,ValueError,IndexError,ZeroDivisionError):return None
