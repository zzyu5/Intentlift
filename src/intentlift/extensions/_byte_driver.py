"""Complete-launch proof and heterogeneous row dependency fusion."""
import math
from . import _byte_simt as B
from . import async_members
from ._cuda_ast import children,walk,qual_type
need=B.need
ty=B.ty

def capture_with(parsed,context,registry,engine):
    abi=parsed['contract']['parameters']; fn=parsed['function']; c=parsed['contract']
    ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']
    if not abi or len(ps)!=len(abi): return async_members.capture(parsed,context,registry)
    for a,p in zip(abi,ps):
        if a['dtype']!='f16' or a['mode'] not in {'input','output'} or ty(p)!='half_t *' or a['name']!=p.get('name') or not a['shape'] or any(type(d) is not int or d<=0 for d in a['shape']) or a['mode']=='output' and (qual_type(p) or '').startswith('const '):
            return async_members.capture(parsed,context,registry)
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None or not any(z.get('kind')=='CUDASharedAttr' for z in walk(body)): return async_members.capture(parsed,context,registry)
    outs=[s for s,a in enumerate(abi) if a['mode']=='output']
    need(outs and len({tuple(abi[s]['shape']) for s in outs})==1,'byte SIMT output domains differ')
    shape=abi[outs[0]]['shape']; need(len(shape)>=2,'byte SIMT row domain requires rank at least two')
    need(c['grid'][1:]==c['block'][1:]==[1,1] and 0<c['block'][0]<=1024 and 0<c['grid'][0]*c['block'][0]<=4096,'byte SIMT launch proof bound')
    it=engine(parsed,abi,ps)
    for bx in range(c['grid'][0]):
        it.bx=bx; it.env=[{} for _ in range(c['block'][0])]
        it.memory={}; it.ready={}; it.epoch=set(); it.shared_reads=set()
        it.statement(body,list(range(c['block'][0])))
        need(not it.groups and not it.pending,'outstanding async copies at return')
    for s in outs:
        need(sorted(off for slot,off in it.writes if slot==s)==list(range(math.prod(abi[s]['shape']))),'byte SIMT output coverage is not exactly once',slot=s)
    # Normalize only exact unary negation of FP32 constants. Partition by typed
    # dependency skeleton; differing operation/control histories are never erased.
    nodes=[]; skeleton=[]; ids={}; kinds=[]
    for op,t,meta,args in it.g.nodes:
        if op=='neg' and nodes[args[0].id][0]=='const' and t=='float':
            op,meta,args='const',-nodes[args[0].id][2],()
        nodes.append((op,t,meta,args))
        key=(op,t,meta[0] if op=='read' else None if op=='const' else meta,tuple(skeleton[a.id] for a in args))
        if key not in ids: ids[key]=len(ids)
        skeleton.append(ids[key]); kinds.append(key)
    rows,cols=math.prod(shape[:-1]),shape[-1]; groups={}
    for row in range(rows):
        key=tuple(skeleton[it.writes[s,row*cols+j].id] for s in outs for j in range(cols))
        groups.setdefault(key,[]).append(row)
    graph=B.Graph(); stores={s:[None]*rows for s in outs}
    for domain in groups.values():
        memo={}
        def fuse(rs):
            key=tuple(r.id for r in rs)
            if key in memo: return memo[key]
            ns=[nodes[r.id] for r in rs]; op,t,meta,args=ns[0]
            need(all(skeleton[r.id]==skeleton[rs[0].id] for r in rs),'row fusion skeleton mismatch')
            if op=='read':
                slot=meta[0]; coords=[]
                for n in ns:
                    rem=n[2][1]; coord=[]
                    for d in reversed(abi[slot]['shape']): coord.append(rem%d); rem//=d
                    coords.append(tuple(reversed(coord)))
                result=graph.node('mapped_read',t,(slot,tuple(domain),tuple(coords)))
            elif op=='const': result=graph.node('mapped_const',t,(tuple(domain),tuple(n[2] for n in ns)))
            else:
                fused=tuple(fuse(tuple(n[3][j] for n in ns)) for j in range(len(args)))
                result=graph.node(op,t,meta,fused)
            memo[key]=result; return result
        for s in outs:
            values=tuple(fuse(tuple(it.writes[s,row*cols+j] for row in domain)) for j in range(cols))
            for row in domain: stores[s][row]=values
    return {'parameters':abi,'shape':tuple(shape),'store':outs[0],'expression':{'op':'byte_rows','nodes':graph.nodes,'stores':stores}}
