"""Finite-launch proof for regular ordered scatter of an immutable scalar load.

Recognizes only AST-bound local integer computations, pointer increments, a single
scalar read, and nested statically bounded stores. Addresses and guards are
checked for every lane and every loop iteration before parallelizing the output.
"""
import math
from ._cuda_ast import children, qual_type, ordered_body, INDEX_COMPARE
from ._ordered_gather import (INTEGER, Miss, bare, ref, integer, decl,
                              pointer_move, subscript, check)
from ._dsl_emit import parallel_headers


def capture(parsed, context, registry):
    abi=parsed['contract']['parameters']
    if len(abi)!=2 or [p.get('mode') for p in abi]!=['input','output'] or any(p.get('dtype')!='f32' or p.get('kind')!='pointer' for p in abi):return None
    fn=parsed['function'];params=[n for n in children(fn) if n.get('kind')=='ParmVarDecl']
    if len(params)!=2 or any(p.get('name')!=a['name'] or qual_type(p).replace('__restrict','').strip().removeprefix('const ')!='float *' for p,a in zip(params,abi)):return None
    contract=parsed['contract'];grid=contract['grid'];block=contract['block']
    if len(grid)!=3 or len(block)!=3 or grid[1:]!=[1,1] or block[1:]!=[1,1] or any(type(n)!=int or n<=0 for n in grid+block) or contract['shared_mem']!=0:return None
    shapes=[tuple(a['shape']) for a in abi]
    if any(not 1<=len(s)<=4 or any(type(d)!=int or d<=0 for d in s) for s in shapes):return None
    insize,outsize=map(math.prod,shapes)
    if outsize>65536 or grid[0]*block[0]>65536:return None
    try:
        stmts=children(next(n for n in children(fn) if n['kind']=='CompoundStmt'))
        check(len(stmts)>=7)
        idx,init=decl(stmts[0]);check(qual_type(idx) in INTEGER)
        guard=children(stmts[1]);check(len(guard)==2 and guard[1]['kind']=='ReturnStmt')
        cond=bare(guard[0]);check(cond['kind']=='BinaryOperator' and cond.get('opcode') in INDEX_COMPARE)
        # Exactly one nested ordered store; no other effects in the body.
        oi,on,obody=ordered_body(stmts[-1]);check(len(obody)==1)
        ij,jn,jbody=ordered_body(obody[0]);check(len(jbody)==1)
        store=jbody[0];check(store['kind']=='BinaryOperator' and store.get('opcode')=='=' and len(children(store))==2)
        dest,value=children(store)
        locals_=[];moves=[];load=None
        for stmt in stmts[2:-1]:
            if stmt['kind']=='DeclStmt':
                d,n=decl(stmt)
                if qual_type(d) in INTEGER:
                    check(load is None and not moves);locals_.append((d,n))
                else:
                    check(qual_type(d)=='float' and load is None and len(moves)==2)
                    load=(d,n)
            elif stmt['kind']=='CompoundAssignOperator':
                check(load is None);moves.append(stmt)
            else:raise Miss()
        check(load is not None and len(moves)==2 and ref(value)==load[0]['id'])
        bindings={p['id']:i for i,p in enumerate(params)}
        check({ref(children(m)[0]) for m in moves}==set(bindings))
        read=bare(load[1]);rkey,ri=subscript(read,bindings);check(bindings[rkey]==0 and qual_type(read) in {'float','const float'})
        dkey,di=subscript(dest,bindings);check(bindings[dkey]==1)
        check(insize*on*jn==outsize)
        addresses={};input_by_out={}
        for bx in range(grid[0]):
            for lane in range(block[0]):
                launch={'blockDim':{'x':block[0],'y':1,'z':1},'blockIdx':{'x':bx,'y':0,'z':0},'threadIdx':{'x':lane,'y':0,'z':0}}
                env={idx['id']:integer(init,{},launch)}
                l,r=(integer(n,env,launch) for n in children(cond))
                if INDEX_COMPARE[cond['opcode']](l,r):continue
                for d,n in locals_:env[d['id']]=integer(n,env,launch)
                for m in moves:pointer_move(m,bindings,env,launch)
                src=env[rkey]+integer(ri,env,launch)
                check(0<=src<insize)
                for ii in range(on):
                    for jj in range(jn):
                        current=dict(env);current[oi]=ii;current[ij]=jj
                        address=env[dkey]+integer(di,current,launch)
                        check(0<=address<outsize and address not in addresses)
                        addresses[address]=(bx,lane,ii,jj)
                        input_by_out[address]=src
        check(len(addresses)==outsize)
        # Prove separable coordinate-repetition map across the ENTIRE launch.
        check(len(shapes[0])==len(shapes[1]))
        factors=[]
        for a,b in zip(*shapes):
            check(b%a==0);factors.append(b//a)
        for linear,source in input_by_out.items():
            rem=linear;expected=0
            for axis,dim in enumerate(shapes[1]):
                stride=math.prod(shapes[1][axis+1:]);coord=rem//stride;rem%=stride
                expected+=(coord//factors[axis])*math.prod(shapes[0][axis+1:])
            check(source==expected)
        return {'parameters':abi,'store':1,'shape':shapes[1],
                'expression':{'op':'proven_repeat_scatter','factors':factors}}
    except (Miss,StopIteration,KeyError,TypeError,ValueError,IndexError,ZeroDivisionError):return None


def emit(program,context,registry):
    abi=program['parameters'];factor=program['expression']['factors']
    coords=tuple('c'+str(i) for i in range(len(factor)))
    args=', '.join(f"arg{i}: I.{('In' if p['mode']=='input' else 'Out')}[I.f32, {tuple(p['shape'])}]" for i,p in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers('arg1',coords)]
    indent='    '*(len(coords)+1)
    source=', '.join(f'({c} // {f})' for c,f in zip(coords,factor))
    lines.append(f"{indent}arg1[{', '.join(coords)}] = arg0[{source}]")
    return '\n'.join(lines)+'\n'
