"""Bounded shared-memory epochs, async-copy provenance and owner-zipped SSA."""
import itertools
import math
import re
from . import simt_members as S
from . import _async_control as C
from . import static_memory as fallback
from intentlift.core.errors import LiftError
from ._cuda_ast import children, qual_type, callee, callee_declaration, source_spelling
need=S.need
ty=S.ty
Ptr=S.Ptr
class Interpreter(C.Interpreter):
    def reset(self,bc):
        self.bc=bc;self.env=[{} for _ in range(self.c['block'][0])]
        self.shared={};self.epoch=0;self.readers={};self.pending={};self.groups=[];self.shared_ids=set()
    def loc(self,x,lane):
        cs=children(x)
        if x.get('kind')=='ArraySubscriptExpr':
            p=self.val(cs[0],lane)
            if isinstance(p,Ptr) and p.slot in self.shared_ids:
                need(p.base=='half_t' and p.width==1 and ty(x)=='half_t','shared access type mismatch')
                off=p.offset+self.integer(self.val(cs[1],lane))
                need(0<=off and (off+1)*2<=self.c['shared_mem'],'shared access out of bounds',address=off*2)
                return ('shared',Ptr(p.slot,off,1,p.base))
        return super().loc(x,lane)
    def load(self,x,lane):
        kind,p=self.loc(x,lane)
        if kind!='shared':return super().load(x,lane)
        key = (p.slot, p.offset)
        need(key in self.shared, 'uninitialized shared read', address=p.offset*2)
        need(key not in self.pending and all(key not in group for group in self.groups),
             'shared read overlaps an outstanding asynchronous write', address=p.offset*2)
        v,owner,epoch=self.shared[key]
        need(epoch<self.epoch or owner==lane,'shared read before producer barrier',address=p.offset*2)
        self.readers.setdefault(key,set()).add((lane,self.epoch));return v
    def shared_store(self,p,lane,v):
        key=(p.slot,p.offset)
        need(p.base=='half_t' and self.g.dtype(v)=='half_t' and 0<=p.offset and (p.offset+1)*2<=self.c['shared_mem'],'shared store type/range')
        need(key not in self.pending and all(key not in group for group in self.groups),
             'shared store overlaps an outstanding asynchronous write', address=p.offset * 2)
        old = self.shared.get(key)
        need(old is None or old[2]<self.epoch or old[1]==lane,'shared write race',address=p.offset*2)
        need(all(e<self.epoch or l==lane for l,e in self.readers.get(key,set())),'shared overwrite races prior read',address=p.offset*2)
        self.shared[key]=(v,lane,self.epoch)
    def store(self,x,lane,v):
        kind,p=self.loc(x,lane)
        if kind == 'shared':
            need(not self.branch, 'data-dependent shared write requires separate effect proof')
            self.shared_store(p, lane, v)
            return
        return super().store(x,lane,v)
    def statement(self,x,active):
        k=x.get('kind')
        if not active:return
        if k=='CallExpr':
            f,args=callee(x);d=callee_declaration(f);name=d['name'];sig=qual_type(d)
            if name in {'__syncthreads','cp_async_commit','cp_async_wait'}:
                need(active==list(range(self.c['block'][0])) and not args and sig=='void ()','nonuniform or invalid synchronization')
                if name=='__syncthreads':self.epoch+=1
                elif name=='cp_async_commit':
                    need(source_spelling(f)==b'tl::cp_async_commit','unbound async commit');self.groups.append(self.pending);self.pending={}
                else:
                    need(source_spelling(f) == b'tl::cp_async_wait<0>' and not self.pending,
                         'asynchronous wait requires all outstanding writes to be committed')
                    groups, self.groups = self.groups, []
                    for group in groups:
                        for (slot, offset), (value, lane) in group.items():
                            self.shared_store(Ptr(slot, offset, 1, 'half_t'), lane, value)
                return
            if name in {'cp_async_gs', 'cp_async_gs_conditional'}:
                need(not self.branch, 'data-dependent asynchronous writes require separate effect proof')
                conditional=name.endswith('_conditional');count=3 if conditional else 2
                expected='void (const void *const, const void *'+(', bool)' if conditional else ')')
                spelling=source_spelling(f).decode('latin-1');m=re.fullmatch('tl::'+name+r'<(4|8|16)>',spelling)
                need(len(args)==count and sig==expected and m is not None and all(ty(a)=='void *' for a in args[:2]) and (not conditional or ty(args[2])=='bool'),'unsupported async copy declaration',signature=sig,spelling=spelling)
                w=int(m[1])//2
                for l in active:
                    dst=self.val(args[0],l);src=self.val(args[1],l);pred=self.integer(self.val(args[2],l)) if conditional else True
                    need(isinstance(dst,Ptr) and dst.slot in self.shared_ids and dst.base=='half_t' and dst.offset%w==0 and 0<=dst.offset and (dst.offset+w)*2<=self.c['shared_mem'],'async destination layout')
                    need(isinstance(src,Ptr) and type(src.slot) is int and src.base=='half_t' and self.abi[src.slot]['mode']=='input' and src.offset%w==0,'async source layout')
                    if pred:need(0<=src.offset and src.offset+w<=math.prod(self.abi[src.slot]['shape']),'async source bounds')
                    for i in range(w):
                        key=(dst.slot,dst.offset+i);need(key not in self.pending and all(key not in g for g in self.groups),'overlapping pending async writes')
                        v=self.g.node('read','half_t',(src.slot,src.offset+i)) if pred else self.g.node('zero','half_t')
                        self.pending[key]=(v,l)
                return
        return super().statement(x,active)

def capture_async(parsed):
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function'];ps=[p for p in children(fn) if p.get('kind')=='ParmVarDecl']
    if not abi or len(ps)!=len(abi) or not c['shared_mem']:return None
    for p,a in zip(ps,abi):
        base={'f16':'half_t','f32':'float'}.get(a['dtype'])
        if base is None or ty(p)!=base+' *' or a['mode'] not in {'input','output'} or not 1<=len(a['shape'])<=4 or any(type(z)is not int or z<=0 for z in a['shape']) or (a['mode']=='output' and (qual_type(p) or '').startswith('const ')):return None
    outs=[i for i,a in enumerate(abi) if a['mode']=='output']
    if len(outs)!=1:return None
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None:return None
    need(c['block'][1:]==[1,1] and all(type(z)is int and z>0 for z in c['grid']+c['block']) and math.prod(c['grid'])*c['block'][0]<=4096 and c['shared_mem']<=65536,'async bounded launch')
    it=Interpreter(parsed,abi,ps)
    for bc in itertools.product(*(range(z) for z in c['grid'])):
        it.reset(bc);it.statement(body,list(range(c['block'][0])))
        need(not it.pending and not it.groups,'async copies left outstanding')
    out=outs[0];n=math.prod(abi[out]['shape'])
    need(sorted(it.writes)==[(out,i) for i in range(n)],'async global write coverage must be exactly once',expected=n,actual=len(it.writes))
    merged=[];cache={}
    def merge(refs):
        key=tuple(r.id for r in refs)
        if key in cache:return cache[key]
        ns=[it.g.nodes[i] for i in key];op,t,meta,args=ns[0]
        need(all(z[1]==t for z in ns),'member result dtype variation')
        if all(z[0] in {'read','zero'} for z in ns):
            slots={z[2][0] for z in ns if z[0]=='read'};need(len(slots)<=1,'nonuniform input binding')
            result=('table',t,(next(iter(slots)) if slots else None,tuple(z[2][1] if z[0]=='read' else -1 for z in ns)),())
        else:
            need(all(z[:3]==(op,t,meta) and len(z[3])==len(args) for z in ns),'nonuniform member operation',operation=op)
            result=(op,t,meta,tuple(merge([z[3][j] for z in ns]) for j in range(len(args))))
        i=len(merged);merged.append(result);cache[key]=i;return i
    root=merge([it.writes[out,i] for i in range(n)])
    return {'parameters':abi,'shape':tuple(abi[out]['shape']),'store':out,'expression':{'op':'async_ssa','nodes':merged,'root':root}}

def capture(parsed,context,registry):
    try:
        result = capture_async(parsed)
    except LiftError as error:
        if error.kind != 'capability_missing':
            raise
        try:
            return fallback.capture(parsed, context, registry)
        except LiftError as fallback_error:
            if fallback_error.kind != 'capability_missing':
                raise
            raise error from fallback_error
    return fallback.capture(parsed,context,registry) if result is None else result

def register(registry):
    registry.stage('cuda.async_or_finite', 'cuda_ast', 'pointwise', capture)
