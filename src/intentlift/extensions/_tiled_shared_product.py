"""Checked parallel shared-memory staging of an ordered f32 product reduction.

Per-launch enumeration proves each shared read's producer and every output
write. This is not a matrix-multiplication name or dimension dispatcher.
"""
import itertools
import math
import operator
from intentlift.core.errors import require
from ._cuda_ast import children, walk, unwrap, assignment, qual_type, callee, callee_declaration


def check(ok, message, **details):
    require(ok, message, kind='capability_missing', **details)


def un(n):
    while n.get('kind') in ('ImplicitCastExpr','ParenExpr','ConstantExpr'):
        check(len(children(n))==1 and (n['kind']!='ImplicitCastExpr' or n.get('castKind') in ('LValueToRValue','ArrayToPointerDecay','NoOp','IntegralCast')),'tiled reduction cast',node_kind=n['kind'],cast_kind=n.get('castKind'))
        n=children(n)[0]
    return n


def ref(n, ident):
    n=un(n)
    return n['kind']=='DeclRefExpr' and n.get('referencedDecl',{}).get('id')==ident


def expr(n, env):
    k=n['kind'];t=qual_type(n)
    check(t in ('int','unsigned int'),'noninteger tiled index',node_kind=k,dtype=t)
    if k in ('ImplicitCastExpr','ParenExpr','ConstantExpr','CStyleCastExpr'):
        check(len(children(n))==1 and (k in ('ParenExpr','ConstantExpr') or n.get('castKind') in ('NoOp','LValueToRValue','IntegralCast')),'unsupported index conversion',cast_kind=n.get('castKind'))
        v=expr(children(n)[0],env)
    elif k=='IntegerLiteral':v=int(n['value'])
    elif k=='DeclRefExpr':
        key=n.get('referencedDecl',{}).get('id')
        check(key in env,'unbound tiled integer local')
        v=env[key]
    elif k=='PseudoObjectExpr':
        refs={z.get('referencedDecl',{}).get('name') for z in walk(n) if z['kind']=='DeclRefExpr'}
        members={z.get('name') for z in walk(n) if z['kind']=='MemberExpr'}
        check(len(refs)==len(members)==1 and next(iter(refs)) in ('threadIdx','blockIdx','blockDim','gridDim') and next(iter(members)) in ('__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'),'unsupported launch axis')
        v=env[next(iter(refs))]['xyz'.index(next(iter(members))[-1])]
    elif k=='BinaryOperator':
        op=n.get('opcode');check(op in ('+','-','*') and len(children(n))==2,'unsupported tiled integer arithmetic',node_kind=k)
        a,b=[expr(x,env) for x in children(n)];v={'+':operator.add,'-':operator.sub,'*':operator.mul}[op](a,b)
    else:check(False,'unsupported tiled index node',node_kind=k)
    if t=='unsigned int':v%=1<<32
    else:check(-(1<<31)<=v<(1<<31),'tiled index overflows signed int')
    return v


def decl(n, dtype=None):
    check(n.get('kind')=='DeclStmt' and len(children(n))==1 and children(n)[0]['kind']=='VarDecl','expected single tiled declaration')
    d=children(n)[0]
    if dtype:check(qual_type(d)==dtype,'tiled declaration dtype',expected=dtype,actual=qual_type(d))
    return d


def access(n, env):
    n=un(n)
    check(n['kind']=='ArraySubscriptExpr' and len(children(n))==2,'expected tiled array access')
    base, idx=children(n);indices=[expr(idx,env)];base=un(base)
    while base['kind']=='ArraySubscriptExpr':
        a,b=children(base);indices.insert(0,expr(b,env));base=un(a)
    check(base['kind']=='DeclRefExpr','expected direct array binding')
    return base['referencedDecl']['id'],tuple(indices)


def loop(n):
    if n['kind']=='AttributedStmt':
        p=children(n);check(len(p)==2 and p[0]['kind']=='LoopHintAttr','unsupported tiled loop hint');n=p[1]
    check(n['kind']=='ForStmt' and len(children(n))==5 and children(n)[1]=={},'tiled reduction loop structure')
    return children(n)


def barrier(n):
    check(n['kind']=='CallExpr','expected shared barrier',node_kind=n['kind'])
    function,args=callee(n);d=callee_declaration(function)
    check(d['name']=='__syncthreads' and qual_type(d)=='void ()' and not args,'non-barrier side effect')


def capture(parsed,context,registry):
    f,c=parsed['function'],parsed['contract'];a=c['parameters'];params=[x for x in children(f) if x['kind']=='ParmVarDecl']
    if not (len(a)==len(params)==3 and [p['mode'] for p in a]==['output','input','input'] and all(p['dtype']=='f32' and len(p['shape'])==2 for p in a)):
        return None
    body=next((x for x in children(f) if x['kind']=='CompoundStmt'),None)
    if body is None:return None
    ss=children(body)
    if not (len(ss)>=4 and any(z['kind']=='VarDecl' and any(q['kind']=='CUDASharedAttr' for q in children(z)) for z in walk(body))):return None
    check(all(p['name']==d['name'] and qual_type(d).replace('__restrict','').strip()==('float *' if i==0 else 'const float *') for i,(p,d) in enumerate(zip(a,params))),'tiled f32 ABI')
    grid,block=c['grid'],c['block'];out_shape=a[0]['shape'];m,n=out_shape
    check(len(grid)==len(block)==3 and all(type(x)==int and x>0 for x in grid+block) and c['shared_mem']==0 and m*n<=65536 and math.prod(grid)*math.prod(block)<=65536 and math.prod(a[1]['shape'])*math.prod(a[2]['shape'])<=100000000,'tiled proof domain')
    check(all(x['kind']=='DeclStmt' for x in ss[:-3]) and ss[-3]['kind']=='ForStmt' and ss[-2]['kind']=='DeclStmt' and ss[-1]['kind']=='BinaryOperator','tiled outer statements')
    top=[decl(x) for x in ss[:-3]]
    check(all(qual_type(d) in ('int','float') and len(children(d))==1 for d in top),'tiled locals must be initialized scalars')
    accumulator=[d for d in top if qual_type(d)=='float']
    check(len(accumulator)==1 and un(children(accumulator[0])[0])['kind']=='IntegerLiteral' and int(un(children(accumulator[0])[0])['value'])==0,'tiled accumulator must start at f32 zero')
    acc=accumulator[0]
    outer=loop(ss[-3]);init,_,cond,step,bd=outer
    check(init['kind']=='DeclStmt' and bd['kind']=='CompoundStmt','tiled loop init/body')
    ivs=children(init)
    check(len(ivs)==2 and all(z['kind']=='VarDecl' and qual_type(z)=='int' and len(children(z))==1 for z in ivs),'tiled induction pair')
    check(cond['kind']=='BinaryOperator' and cond.get('opcode') in ('<=','<'),'tiled loop condition')
    check(step['kind']=='BinaryOperator' and step.get('opcode')==',' and len(children(step))==2,'tiled induction increments')
    def increment(node,d):
        check(node['kind']=='CompoundAssignOperator' and node.get('opcode')=='+=' and ref(children(node)[0],d['id']),'tiled induction increment');return children(node)[1]
    steps=[increment(x,d) for x,d in zip(children(step),ivs)]
    bs=children(bd)
    check(len(bs)==7,'tiled shared staging, barriers and ordered accumulation')
    shared=[decl(bs[i]) for i in (0,1)]
    check(all(any(x['kind']=='CUDASharedAttr' for x in children(d)) and not any(x['kind'] not in ('CUDASharedAttr','AlignedAttr') for x in children(d)) for d in shared),'expected uninitialized shared tiles')
    sizes=[]
    for d in shared:
        import re
        match=re.fullmatch(r'float\[(\d+)\]\[(\d+)\]',qual_type(d) or '')
        check(match is not None,'expected two-dimensional f32 shared array')
        sizes.append(tuple(map(int,match.groups())))
    load_pairs=[assignment(x) for x in bs[2:4]]
    barrier(bs[4]);inner=loop(bs[5]);barrier(bs[6])
    ii=decl(inner[0],'int');check(len(children(ii))==1 and un(children(ii)[0])['kind']=='IntegerLiteral' and int(un(children(ii)[0])['value'])==0,'ordered reduction start')
    ic=inner[2];st=inner[3]
    check(ic['kind']=='BinaryOperator' and ic.get('opcode')=='<' and ref(children(ic)[0],ii['id']) and st['kind']=='UnaryOperator' and st.get('opcode')=='++' and ref(children(st)[0],ii['id']),'ordered reduction iteration')
    innerbody=inner[4]
    if innerbody['kind']=='CompoundStmt':
        check(len(children(innerbody))==1,'reduction single update');innerbody=children(innerbody)[0]
    check(innerbody['kind']=='CompoundAssignOperator' and innerbody.get('opcode')=='+=' and ref(children(innerbody)[0],acc['id']) and qual_type(innerbody)=='float','f32 ordered accumulator update')
    product=un(children(innerbody)[1]);check(product['kind']=='BinaryOperator' and product.get('opcode')=='*' and qual_type(product)=='float','f32 product');factors=children(product)
    check(all(qual_type(x)=='float' for x in factors),'f32 staged operands')
    dst,val=assignment(ss[-1]);check(ref(val,acc['id']) and qual_type(dst)=='float','tiled output must use accumulator')
    trailing=decl(ss[-2],'int');check(len(children(trailing))==1,'tiled output index initializer')
    shape={d['id']:dims for d,dims in zip(shared,sizes)};inputs={d['id']:i for i,d in enumerate(params) if i in (1,2)}
    check({access(x,{'__unbound__':0})[0] for x,y in []}==set(),'')
    owners=set();shared_maps=[];reduction_len=None
    for block_xyz in itertools.product(*(range(x) for x in grid)):
        lanes={}
        for thread_xyz in itertools.product(*(range(x) for x in block)):
            e={'blockIdx':block_xyz,'threadIdx':thread_xyz,'blockDim':tuple(block),'gridDim':tuple(grid)}
            for d in top:
                if d is not acc:e[d['id']]=expr(children(d)[0],e)
            e[trailing['id']]=expr(children(trailing)[0],e)
            start=[expr(children(d)[0],e) for d in ivs]
            bound=expr(children(cond)[1],e)
            check(ref(children(cond)[0],ivs[0]['id']),'tiled outer condition index')
            stride=[expr(x,e) for x in steps]
            check(all(v>0 for v in stride),'tiled loop must advance')
            triples=[];iteration=0
            while (start[0]+iteration*stride[0]<=bound if cond['opcode']=='<=' else start[0]+iteration*stride[0]<bound):
                check(iteration<1024,'tiled loop length exceeds proof domain')
                env=dict(e);env.update({d['id']:start[i]+iteration*stride[i] for i,d in enumerate(ivs)})
                ii_start=expr(children(ii)[0],env);limit=expr(children(ic)[1],env)
                check(ii_start==0 and 0<limit<=1024,'invalid inner reduction bound')
                for k in range(limit):
                    env[ii['id']]=k
                    trace=[]
                    for factor in factors:
                        ident,axes=access(factor,env)
                        check(ident in shape and len(axes)==2 and all(0<=j<s for j,s in zip(axes,shape[ident])),'shared read out of range')
                        trace.append((ident,axes))
                    triples.append(tuple(trace))
                iteration+=1
            lanes[thread_xyz]=(e,triples,[(start[i]+j*stride[i]) for j in range(iteration) for i in (0,)],iteration)
        # Each outer iteration performs all tile writes before the first barrier;
        # build producer maps and check every read after the first barrier.
        n_iter={v[3] for v in lanes.values()};check(len(n_iter)==1,'divergent shared staging')
        producers=[]
        for it in range(next(iter(n_iter))):
            staged={}
            for thread_xyz,(e,_,_,_) in lanes.items():
                env=dict(e);env.update({d['id']:expr(children(d)[0],e)+it*expr(steps[j],e) for j,d in enumerate(ivs)})
                for target,source in load_pairs:
                    sid,axes=access(target,env);check(sid in shape and len(axes)==2 and all(0<=v<s for v,s in zip(axes,shape[sid])),'shared staging write out of range')
                    pid,paxes=access(source,env);check(pid in inputs and len(paxes)==1,'shared staging source must be input')
                    slot=inputs[pid];flat=paxes[0];check(0<=flat<math.prod(a[slot]['shape']),'global load out of bounds')
                    check((sid,axes) not in staged,'shared tile multiple writers');staged[(sid,axes)]=(slot,flat)
            producers.append(staged)
        for thread_xyz,(e,reads,_,count) in lanes.items():
            output_id,output_axes=access(dst,e);check(output_id==params[0]['id'] and len(output_axes)==1,'output pointer must be direct')
            flat=output_axes[0];check(0<=flat<m*n and flat not in owners,'output must be written exactly once');owners.add(flat)
            row,col=divmod(flat,n);pairs=[];index=0
            for it in range(count):
                env=dict(e);env.update({d['id']:expr(children(d)[0],e)+it*expr(steps[j],e) for j,d in enumerate(ivs)})
                length=expr(children(ic)[1],env)
                for k in range(length):
                    check(index<len(reads),'shared read count mismatch')
                    tr=reads[index];index+=1
                    pair=[]
                    for key in tr:
                        check(key in producers[it],'shared read lacks staged producer')
                        pair.append(producers[it][key])
                    pairs.append(tuple(pair))
            check(index==len(reads),'shared loop read count mismatch')
            if reduction_len is None:reduction_len=len(pairs)
            check(len(pairs)==reduction_len,'inconsistent reduction length')
            for k,pair in enumerate(pairs):
                check(pair==((1,row*a[1]['shape'][1]+k),(2,k*a[2]['shape'][1]+col)),'ordered staged input addresses differ from row/column product',block=block_xyz,thread=thread_xyz,reduction=k,actual=pair)
    check(a[1]['shape']==[m,reduction_len] and a[2]['shape']==[reduction_len,n] and len(owners)==m*n,'tiled ordered reduction or output coverage mismatch')
    return {'parameters':a,'shape':tuple(out_shape),'store':0,'expression':{'op':'tiled_shared_product','lhs':1,'rhs':2,'terms':reduction_len}}
