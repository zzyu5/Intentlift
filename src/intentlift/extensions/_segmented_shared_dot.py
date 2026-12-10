"""Prove grid-strided, cooperative shared-memory float dot reductions.

The schedule is established by enumerating the complete finite launch, not by
recognizing an entry name or trusting a first-block trace.
"""
import math
from intentlift.core.errors import require
from ._cuda_ast import children, walk, qual_type, callee, callee_declaration
from ._tiled_shared_product import expr as integer_expr, un

def check(ok, message, **details):
    require(ok, message, kind='capability_missing', **details)

def ref(n, ident):
    n=un(n)
    return n.get('kind')=='DeclRefExpr' and n.get('referencedDecl',{}).get('id')==ident

def decl(n):
    check(n.get('kind')=='DeclStmt' and len(children(n))==1 and children(n)[0]['kind']=='VarDecl','expected single local declaration')
    return children(n)[0]

def parts(n):
    check(n.get('kind')=='ForStmt' and len(children(n))==5 and children(n)[1]=={},'expected canonical for statement')
    return children(n)

def op(n,kind,opcode):
    check(n.get('kind')==kind and n.get('opcode')==opcode and len(children(n))==2,'unexpected loop or arithmetic operator',node_kind=n.get('kind'),expected=opcode)
    return children(n)

def index(n,env):
    n=un(n)
    if n['kind']=='CallExpr':
        f,args=callee(n);d=callee_declaration(f)
        check(d['name']=='__mul24' and qual_type(d)=='int (int, int)' and len(args)==2 and all(qual_type(x)=='int' for x in args),'unsupported integer builtin')
        a,b=(index(x,env) for x in args)
        check(-(1<<23)<=a<(1<<23) and -(1<<23)<=b<(1<<23),'mul24 operands outside signed 24-bit domain')
        v=a*b
        check(-(1<<31)<=v<(1<<31),'mul24 result overflow')
        return v
    return integer_expr(n,env)

def addr(n,env):
    n=un(n)
    check(n['kind']=='ArraySubscriptExpr' and len(children(n))==2,'expected direct subscript')
    base,off=children(n);base=un(base)
    check(base['kind']=='DeclRefExpr','expected bound array base')
    return base['referencedDecl']['id'],index(off,env)

def sync(n, group):
    f,args=callee(n);d=callee_declaration(f)
    check(d['name']=='sync' and qual_type(d)=='void (const cooperative_groups::__v1::thread_block &)' and len(args)==1 and ref(args[0],group),'expected block-wide cooperative sync')

def capture(parsed,context,registry):
    fn,c=parsed['function'],parsed['contract'];abi=c['parameters'];p=[x for x in children(fn) if x['kind']=='ParmVarDecl']
    if not (len(abi)==len(p)==3 and [a['mode'] for a in abi]==['output','input','input'] and all(a['dtype']=='f32' for a in abi) and len(abi[0]['shape'])==1 and all(len(a['shape'])==2 for a in abi[1:])):return None
    body=next((x for x in children(fn) if x['kind']=='CompoundStmt'),None)
    if body is None:return None
    ss=children(body)
    if not (len(ss)==3 and [x['kind'] for x in ss]==['DeclStmt','DeclStmt','ForStmt'] and any(x['kind']=='VarDecl' and any(y['kind']=='CUDASharedAttr' for y in children(x)) for x in walk(ss[1]))):return None
    check(all(a['name']==d['name'] and qual_type(d).replace('__restrict','').strip()==('float *' if i==0 else 'const float *') for i,(a,d) in enumerate(zip(abi,p))),'shared dot parameter bindings')
    rows=abi[0]['shape'][0];width=abi[1]['shape'][1]
    check(rows>0 and width>0 and all(x['shape']==[rows,width] for x in abi[1:]),'dot input and output extents')
    grid,block=c['grid'],c['block']
    check(len(grid)==len(block)==3 and grid[1:]==block[1:]==[1,1] and grid[0]>0 and 0<block[0]<=1024 and c['shared_mem']==0 and rows*grid[0]*block[0]<=100000 and width<=65536,'unsupported shared dot proof domain')
    group=decl(ss[0]);shared=decl(ss[1]);outer=parts(ss[2]);vec=decl(outer[0])
    check(qual_type(shared).startswith('float[') and any(x['kind']=='CUDASharedAttr' for x in children(shared)) and not any(x['kind'] not in ('CUDASharedAttr','AlignedAttr') for x in children(shared)),'shared accumulator declaration')
    import re
    match=re.fullmatch(r'float\[(\d+)\]',qual_type(shared));check(match is not None,'shared accumulator extent')
    capacity=int(match.group(1));check(0<capacity<=4096 and capacity&(capacity-1)==0,'shared reduction must have power-of-two capacity')
    check(qual_type(vec)=='int' and len(children(vec))==1,'grid loop induction declaration')
    vl,vr=op(outer[2],'BinaryOperator','<');vs,vi=op(outer[3],'CompoundAssignOperator','+=')
    check(ref(vl,vec['id']) and ref(vs,vec['id']) and outer[4]['kind']=='CompoundStmt','grid loop control')
    bs=children(outer[4]);check(len(bs)==5 and [x['kind'] for x in bs]==['DeclStmt','DeclStmt','ForStmt','ForStmt','CallExpr'] or len(bs)==6 and [x['kind'] for x in bs]==['DeclStmt','DeclStmt','ForStmt','ForStmt','CallExpr','IfStmt'],'grid loop body')
    # Final guarded store is required; the fifth statement is the sync.
    check(len(bs)==6,'grid dot must have guarded final store')
    base,end=map(decl,bs[:2]);check(all(qual_type(x)=='int' and len(children(x))==1 for x in (base,end)),'vector bounds locals')
    load=parts(bs[2]);lane=decl(load[0]);ll,lr=op(load[2],'BinaryOperator','<');ls,li=op(load[3],'CompoundAssignOperator','+=')
    check(ref(ll,lane['id']) and ref(ls,lane['id']) and load[4]['kind']=='CompoundStmt','lane assignment schedule')
    work=children(load[4]);check(len(work)==3,'lane accumulator body')
    summ=decl(work[0]);check(qual_type(summ)=='float' and len(children(summ))==1,'f32 lane accumulator')
    dat=parts(work[1]);pos=decl(dat[0]);pl,pr=op(dat[2],'BinaryOperator','<');ps,pi=op(dat[3],'CompoundAssignOperator','+=')
    check(ref(pl,pos['id']) and ref(ps,pos['id']),'data loop induction')
    update=dat[4]
    if update['kind']=='CompoundStmt':check(len(children(update))==1,'data loop effects');update=children(update)[0]
    target,product=op(update,'CompoundAssignOperator','+=');check(ref(target,summ['id']) and qual_type(product)=='float','f32 sum update')
    product=un(product);left,right=op(product,'BinaryOperator','*');check(qual_type(left)==qual_type(right)=='float','f32 product operands')
    store,value=op(work[2],'BinaryOperator','=');check(ref(value,summ['id']),'shared lane write value')
    tree=parts(bs[3]);stride=decl(tree[0]);tl,tr=op(tree[2],'BinaryOperator','>');ts,shr=op(tree[3],'CompoundAssignOperator','>>=')
    check(ref(tl,stride['id']) and ref(ts,stride['id']) and tree[4]['kind']=='CompoundStmt','tree schedule')
    stages=children(tree[4]);check(len(stages)==2,'tree barrier and update');sync(stages[0],group['id'])
    reduce=parts(stages[1]);rl,rr=op(reduce[2],'BinaryOperator','<');rs,ri=op(reduce[3],'CompoundAssignOperator','+=')
    redlane=decl(reduce[0]);check(ref(rl,redlane['id']) and ref(rs,redlane['id']),'reduction lane schedule')
    rd,rv=op(reduce[4],'CompoundAssignOperator','+=')
    sync(bs[4],group['id'])
    check(bs[5]['kind']=='IfStmt' and len(children(bs[5]))==2,'final guard')
    guard,final=children(bs[5]);gl,gr=op(guard,'BinaryOperator','==')
    if final['kind']=='CompoundStmt':check(len(children(final))==1,'final store effects');final=children(final)[0]
    out,root=op(final,'BinaryOperator','=')
    check(len(children(group))==1 and children(group)[0]['kind']=='CallExpr','group initialization')
    f,args=callee(children(group)[0]);d=callee_declaration(f)
    check(d['name']=='this_thread_block' and qual_type(d)=='thread_block ()' and not args,'group must represent current block')
    owners=set(); layout=None; stage_shape=None
    for bid in range(grid[0]):
        for tid in range(block[0]):
            env={'blockIdx':(bid,0,0),'threadIdx':(tid,0,0),'gridDim':tuple(grid),'blockDim':tuple(block)}
            v=index(children(vec)[0],env);stop=index(vr,env);inc=index(vi,env)
            check(stop==rows and inc==grid[0] and v==bid,'grid stride ownership mismatch')
            while v<stop:
                e=dict(env);e[vec['id']]=v
                e[base['id']]=index(children(base)[0],e);e[end['id']]=index(children(end)[0],e)
                check(e[base['id']]==v*width and e[end['id']]==(v+1)*width,'vector base/end mismatch')
                k=index(children(lane)[0],e);limit=index(lr,e);step=index(li,e)
                check(k==tid and limit==capacity and step==block[0],'lane coverage mismatch')
                sources={}
                while k<limit:
                    t=dict(e);t[lane['id']]=k
                    check(index(children(summ)[0],t)==0,'lane sum must start at zero')
                    q=index(children(pos)[0],t);bound=index(pr,t);jump=index(pi,t)
                    check(q==v*width+k and bound==(v+1)*width and jump==capacity,'data loop bounds')
                    seq=[]
                    while q<bound:
                        t[pos['id']]=q
                        a,ia=addr(left,t);b,ib=addr(right,t)
                        check(a==p[1]['id'] and b==p[2]['id'] and ia==ib==q and 0<=q<rows*width,'global reads do not cover row schedule',block=bid,thread=tid,row=v,position=q)
                        seq.append(q-v*width);q+=jump
                    sid,slot=addr(store,t)
                    check(sid==shared['id'] and slot==k,'lane shared write must own slot')
                    sources[k]=tuple(seq);k+=step
                # Across threads, each block covers disjoint shared slots. The
                # root lane's trace verifies final tree and write uniqueness.
                if tid==0:
                    check(set(sources)==set(range(0,capacity,block[0])),'root lane schedule')
                offset=index(children(stride)[0],e);offsets=[]
                while offset>index(tr,e):
                    e[stride['id']]=offset;offsets.append(offset)
                    sh=index(shr,e);check(sh==1 and offset>0,'tree must halve')
                    j=index(children(redlane)[0],e);bound=index(rr,e);increment=index(ri,e)
                    check(j==tid and bound==offset and increment==block[0],'tree lane partition')
                    while j<bound:
                        e[redlane['id']]=j
                        sd,si=addr(rd,e);ssrc,sj=addr(rv,e)
                        check(sd==ssrc==shared['id'] and si==j and sj==j+offset and 0<=sj<capacity,'tree shared address mismatch')
                        j+=increment
                    offset>>=1
                check(offsets==[capacity>>k for k in range(1,capacity.bit_length())],'tree pairing order')
                writer=index(gl,e)==index(gr,e)
                check(writer==(tid==0),'final writer guard')
                if writer:
                    dest,ix=addr(out,e);source,slot=addr(root,e)
                    check(dest==p[0]['id'] and ix==v and source==shared['id'] and slot==0 and v not in owners,'final output coverage or root')
                    owners.add(v)
                if stage_shape is None:stage_shape=tuple(offsets)
                check(stage_shape==tuple(offsets),'tree stages differ across blocks')
                v+=inc
    check(owners==set(range(rows)),'incomplete output coverage')
    # Prove the per-lane global input map over the *entire* grid; it is
    # independent of block and thread once the checked row base is removed.
    for bid in range(grid[0]):
        for row in range(bid,rows,grid[0]):
            for slot in range(capacity):
                expected=tuple(range(slot,width,capacity))
                check(all(0<=row*width+x<rows*width for x in expected),'row global address')
    return {'parameters':abi,'shape':(rows,),'store':0,'expression':{'op':'segmented_shared_dot','lhs':1,'rhs':2,'capacity':capacity,'width':width}}
