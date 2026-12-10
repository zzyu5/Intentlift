"""Bounded byte-accurate staging and packed conversions atop SIMT control lowering."""
import math
import re
from dataclasses import dataclass
from . import simt_members as S
from . import async_emit
from ._cuda_ast import children, walk, qual_type, callee, callee_declaration, source_spelling
from ._dsl_emit import parallel_headers, select_ranges
need = S.need
ty = S.ty
TYPES = {'float':(4,'float',1), 'half_t':(2,'half_t',1),
         'half2':(4,'half_t',2), '__half2':(4,'half_t',2),
         'float2':(8,'float',2), 'float4':(16,'float',4),
         'uint2':(8,None,0), 'uint4':(16,None,0),
         'ulonglong4':(32,None,0), 'unsigned char':(1,None,0)}

@dataclass(frozen=True)
class P:
    slot: object
    off: int
    typ: str

@dataclass(frozen=True)
class Raw:
    cells: tuple

class Graph(S.Graph):
    def node(self, op, t, meta=(), args=()):
        key = (op,t,meta,tuple(args))
        if key not in self.ids:
            need(len(self.nodes) < 3000000, 'byte SIMT graph budget exceeded')
            self.ids[key] = len(self.nodes); self.nodes.append(key)
        return S.Ref(self.ids[key])

class Interpreter(S.Interpreter):
    def __init__(self, parsed, abi, ps):
        super().__init__(parsed,abi,ps)
        self.g = Graph(); self.memory = {}; self.extents = {}; self.shared = set()
        self.pending = {}; self.groups = []; self.ready = {}; self.epoch = set(); self.shared_reads = set()
        self.locals = set(); self.events = 0

    def ptype(self,t):
        return t[:-2].strip() if t.endswith(' *') and t[:-2].strip() in TYPES else None

    def bounds(self,p,n):
        extent = math.prod(self.abi[p.slot]['shape'])*TYPES['half_t'][0] if type(p.slot) is int else self.extents[p.slot]
        need(0 <= p.off and p.off+n <= extent, 'byte SIMT address out of range', slot=p.slot, address=p.off, size=n, extent=extent)

    def mem(self,p,l):
        return self.memory if p.slot in self.shared else self.env[l]

    def getraw(self,p,l,n):
        self.bounds(p,n)
        if type(p.slot) is int:
            need(self.abi[p.slot]['mode']=='input', 'byte SIMT global read direction')
            need(p.off%2==0 and n%2==0, 'byte SIMT input copy must preserve half cells')
            cells=[]
            for off in range(p.off,p.off+n,2):
                v=self.g.node('read','half_t',(p.slot,off//2))
                cells.extend(((v,0,'half_t'),(v,1,'half_t')))
            return Raw(tuple(cells))
        mem=self.mem(p,l); cells=[]
        for off in range(p.off,p.off+n):
            key=(p.slot,off)
            need(key in mem, 'byte SIMT uninitialized memory', slot=p.slot,address=off)
            if p.slot in self.shared:
                need(key in self.ready, 'shared read before completed copy and block synchronization', address=off)
                self.shared_reads.add(key)
            cells.append(mem[key])
        return Raw(tuple(cells))

    def unpack(self,raw,t):
        size,base,w=TYPES[t]
        need(len(raw.cells)==size,'byte SIMT packed size mismatch')
        if base is None: return raw
        stride=TYPES[base][0]; result=[]
        for start in range(0,size,stride):
            v=raw.cells[start][0]
            need(all(raw.cells[start+j]==(v,j,base) for j in range(stride)), 'byte SIMT reinterpretation changes scalar representation',dtype=t)
            result.append(v)
        return result[0] if w==1 else tuple(result)

    def pack(self,v,t):
        size,base,w=TYPES[t]
        if isinstance(v,Raw):
            need(len(v.cells)==size,'opaque packed value size mismatch'); return v
        vs=v if isinstance(v,tuple) else (v,)
        need(base is not None and len(vs)==w and all(self.g.dtype(z)==base for z in vs), 'byte SIMT store type mismatch',expected=t)
        return Raw(tuple((z,j,base) for z in vs for j in range(TYPES[base][0])))

    def putraw(self,p,l,raw):
        n=len(raw.cells); self.bounds(p,n)
        if type(p.slot) is int:
            need(not self.branch and self.abi[p.slot]['mode']=='output' and p.off%2==0 and n%2==0,'byte SIMT global store direction or alignment')
            for i in range(0,n,2):
                v=self.unpack(Raw(raw.cells[i:i+2]),'half_t'); key=(p.slot,(p.off+i)//2)
                need(key not in self.writes,'byte SIMT duplicate output owner',slot=p.slot,address=key[1])
                self.writes[key]=v
        else:
            mem=self.mem(p,l)
            for i,c in enumerate(raw.cells):
                key=(p.slot,p.off+i)
                if p.slot in self.shared:
                    need(not self.branch and key not in self.epoch and key not in self.shared_reads,
                         'byte SIMT shared writes overlap an access in the same synchronization epoch',address=key[1])
                    self.epoch.add(key); self.ready.pop(key,None)
                mem[key]=c

    def loc(self,x,l):
        k=x.get('kind'); cs=children(x)
        if k=='ParenExpr' or k=='ImplicitCastExpr' and x.get('castKind') in {'NoOp','LValueToRValue'}:
            need(len(cs)==1 and ty(x)==ty(cs[0]),'byte SIMT lvalue wrapper mismatch'); return self.loc(cs[0],l)
        if k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id')
            if key in self.locals: return ('memory',P(key,0,ty(x)))
            return super().loc(x,l)
        if k=='ArraySubscriptExpr':
            p=self.val(cs[0],l); i=self.integer(self.val(cs[1],l))
            need(isinstance(p,P),'byte SIMT subscript is not pointer')
            p=P(p.slot,p.off+i*TYPES[p.typ][0],p.typ)
        elif k=='UnaryOperator' and x.get('opcode')=='*': p=self.val(cs[0],l)
        else: need(False,'unsupported byte SIMT lvalue',node_kind=k)
        need(isinstance(p,P) and p.typ==ty(x),'byte SIMT lvalue type mismatch',actual=ty(x))
        size=TYPES[p.typ][0]; self.bounds(p,size)
        need(p.off%size==0,'byte SIMT unaligned typed access',address=p.off,size=size)
        return ('memory',p)

    def load(self,x,l):
        _,p=self.loc(x,l); return self.unpack(self.getraw(p,l,TYPES[p.typ][0]),p.typ)

    def store(self,x,l,v):
        kind,p=self.loc(x,l)
        if kind=='scalar': return super().store(x,l,v)
        self.putraw(p,l,self.pack(v,p.typ))

    def val(self,x,l):
        k=x.get('kind'); cs=children(x); t=ty(x)
        if k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id')
            if key in self.bindings: return P(self.bindings[key],0,'half_t')
            if key in self.locals: return self.load(x,l)
        if k in {'ImplicitCastExpr','CStyleCastExpr','CXXStaticCastExpr'} and len(cs)==1:
            ck=x.get('castKind')
            if ck in {'ArrayToPointerDecay','BitCast'}:
                v=self.val(cs[0],l)
                need(isinstance(v,P),'byte SIMT pointer cast source',cast_kind=ck)
                if t=='void *': return v
                target=self.ptype(t)
                need(target is not None and v.off%TYPES[target][0]==0,'byte SIMT pointer cast alignment or type',result_type=t)
                if ck=='ArrayToPointerDecay': need(target==v.typ,'byte SIMT decay changes element type')
                return P(v.slot,v.off,target)
            if ck=='UserDefinedConversion':
                need(t==ty(cs[0])=='float','byte SIMT conversion wrapper mismatch'); return self.val(cs[0],l)
        if k=='UnaryOperator' and x.get('opcode')=='&':
            kind,p=self.loc(cs[0],l); need(kind=='memory','byte SIMT address of scalar unsupported'); return p
        if k=='BinaryOperator':
            op=x.get('opcode')
            if op in {'+','-'}:
                a=self.val(cs[0],l)
                if isinstance(a,P):
                    need(self.ptype(t)==a.typ,'byte SIMT pointer arithmetic dtype')
                    return P(a.slot,a.off+(1 if op=='+' else -1)*self.integer(self.val(cs[1],l))*TYPES[a.typ][0],a.typ)
            if op=='/':
                need(t=='float' and all(ty(z)=='float' for z in cs),'byte SIMT division dtype')
                return self.g.node('binary','float','/',tuple(self.g.ref(self.val(z,l)) for z in cs))
        if k=='CXXMemberCallExpr':
            need(t=='float' and len(cs)==1 and cs[0].get('kind')=='MemberExpr' and cs[0].get('name')=='operator float' and len(children(cs[0]))==1 and ty(children(cs[0])[0])=='half_t','unsupported byte SIMT member conversion')
            v=self.val(children(cs[0])[0],l)
            need(self.g.dtype(v)=='half_t','half conversion operand dtype')
            return self.g.node('cast','float',args=(v,))
        if k=='CallExpr':
            f,args=callee(x); d=callee_declaration(f); name=d['name']; sig=qual_type(d)
            if name=='__float22half2_rn':
                need(t=='__half2' and sig=='__half2 (const float2)' and len(args)==1 and ty(args[0])=='float2','packed round-to-nearest conversion signature',signature=sig)
                v=self.val(args[0],l); need(isinstance(v,tuple) and len(v)==2,'packed float2 conversion arity')
                return tuple(self.g.node('cast','half_t',args=(z,)) for z in v)
            if name in {'exp2f','log2f'}:
                need(t=='float' and sig=='float (float)' and len(args)==1 and ty(args[0])=='float','byte SIMT math signature',signature=sig)
                return self.g.node('math','float',name[:-1],(self.val(args[0],l),))
        return super().val(x,l)

    def statement(self,x,active):
        if not active: return
        self.events+=len(active); need(self.events<8000000,'byte SIMT finite execution budget exceeded')
        self.steps=0
        k=x.get('kind'); cs=children(x)
        if k=='DeclStmt':
            for d in cs:
                t=ty(d); init=children(d); key=d['id']
                attrs=[z for z in init if z.get('kind','').endswith('Attr')]
                expr=[z for z in init if z not in attrs]
                if any(z.get('kind')=='CUDASharedAttr' for z in attrs):
                    need(t=='unsigned char[]' and d.get('storageClass')=='extern','unsupported byte SIMT shared declaration',dtype=t)
                    region = ('dynamic_shared',)
                    self.shared.add(region); self.extents[region] = self.c['shared_mem']
                    for lane in active: self.env[lane][key] = P(region, 0, 'unsigned char')
                    continue
                m=re.fullmatch(r'(float|half_t)\[(\d+)\]',t)
                if m or t in TYPES and t not in {'float','half_t','unsigned char'}:
                    need(not d.get('storageClass') and not attrs,'unsupported byte SIMT private storage')
                    base=m[1] if m else t; n=int(m[2]) if m else 1
                    need(0<n<=1024,'private storage extent exceeds bound')
                    self.extents[key]=TYPES[base][0]*n
                    if m:
                        need(not expr or base=='half_t' and len(expr)==1 and expr[0].get('kind')=='CXXConstructExpr' and expr[0].get('ctorType',{}).get('qualType')=='void () noexcept' and not children(expr[0]),'unsupported private array initialization')
                        for l in active: self.env[l][key]=P(key,0,base)
                    else:
                        self.locals.add(key)
                        need(len(expr)<=1,'private packed initializer arity')
                        for l in active:
                            for off in range(self.extents[key]): self.env[l].pop((key,off),None)
                            if expr: self.putraw(P(key,0,base),l,self.pack(self.val(expr[0],l),base))
                    continue
                super().statement({'kind':'DeclStmt','inner':[d]},active)
            return
        if k=='CXXOperatorCallExpr':
            f,args=callee(x); d=callee_declaration(f); t=ty(args[0]) if args else ''
            if t in TYPES:
                need(d['name']=='operator=' and len(args)==2 and ty(args[1])==t and qual_type(d) in {f'{t} &(const {t} &) noexcept', f'{t} &({t} &&) noexcept'},'byte SIMT packed assignment signature',signature=qual_type(d))
                vals={l:self.val(args[1],l) for l in active}
                for l in active: self.store(args[0],l,vals[l])
                return
        if k=='CallExpr':
            f,args=callee(x); d=callee_declaration(f); name=d['name']; sig=qual_type(d)
            if name=='cp_async_gs':
                need(not self.branch, 'data-dependent asynchronous writes require a separate effect proof')
                spelling=source_spelling(f).decode('latin-1'); m=re.fullmatch(r'tl::cp_async_gs<(4|8|16)>',spelling)
                need(m and sig=='void (const void *const, const void *)' and len(args)==2 and all(ty(z)=='void *' for z in args),'unsupported async copy signature',signature=sig,spelling=spelling)
                n=int(m[1])
                for l in active:
                    dest,src=(self.val(z,l) for z in args)
                    need(isinstance(dest,P) and dest.slot in self.shared and isinstance(src,P) and type(src.slot) is int and dest.off%n==src.off%n==0,'async copy address space or alignment')
                    raw=self.getraw(src,l,n); self.bounds(dest,n)
                    for i,c in enumerate(raw.cells):
                        key=(dest.slot,dest.off+i); need(key not in self.pending and key not in self.epoch and key not in self.shared_reads, 'async copy overlaps an access in the same synchronization epoch')
                        self.pending[key]=c; self.epoch.add(key); self.ready.pop(key,None)
                return
            if name in {'cp_async_commit','cp_async_wait','__syncthreads'}:
                need(sig=='void ()' and not args and active==list(range(self.c['block'][0])) and not self.branch,'byte SIMT synchronization requires complete block',signature=sig)
                if name=='cp_async_commit':
                    need(source_spelling(f).decode('latin-1')=='tl::cp_async_commit','async commit binding')
                    self.groups.append(self.pending); self.pending={}
                elif name=='cp_async_wait':
                    need(source_spelling(f).decode('latin-1')=='tl::cp_async_wait<0>' and not self.pending,'only complete committed async wait supported')
                    for group in self.groups: self.memory.update(group)
                    self.groups=[]
                else:
                    need(not self.groups and not self.pending,'block barrier with outstanding asynchronous copies')
                    self.ready.update(self.memory); self.epoch.clear(); self.shared_reads.clear()
                return
            if name=='store_global_256':
                need(source_spelling(f).decode('latin-1')=='tl::store_global_256' and len(args)==2 and ty(args[0])=='ulonglong4 *' and ty(args[1])=='ulonglong4' and sig=='void (ulonglong4 *, ulonglong4)','packed global store signature',signature=sig)
                for l in active:
                    p=self.val(args[0],l); v=self.val(args[1],l)
                    need(isinstance(p,P) and type(p.slot) is int,'global store address space')
                    self.putraw(p,l,self.pack(v,'ulonglong4'))
                return
        return super().statement(x,active)


def emit(program,context,registry):
    e=program['expression']
    if e['op'] != 'byte_ssa':
        return async_emit.emit(program, context, registry)
    abi=program['parameters']; nodes=e['nodes']; stores=e['stores']; out=program['store']; rank=len(program['shape'])
    coords=tuple('a'+str(i) for i in range(rank-2))+('row','col'); outer=coords[:-1]
    anns=', '.join(f"arg{s}: I.{'In' if a['mode']=='input' else 'Out'}[I.{a['dtype']}, {tuple(a['shape'])}]" for s,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*parallel_headers(f'arg{out}',outer)]
    indent='    '*(len(outer)+1)
    live=set(); stack=[v for vs in stores.values() for v in vs]
    while stack:
        r=stack.pop()
        if r.id in live: continue
        live.add(r.id); stack.extend(nodes[r.id][3])
    for i,(op,t,meta,args) in enumerate(nodes):
        if i not in live: continue
        ns=[f'v{a.id}' for a in args]
        if op=='const':
            text=('I.inf' if meta>0 else '-I.inf') if t=='float' and math.isinf(meta) else f'I.f32({meta!r})' if t=='float' else str(meta)
        elif op=='row_read': text=f"arg{meta[0]}[{', '.join([str(z) for z in meta[1]]+['row',str(meta[2])])}]"
        elif op=='fixed_read': text=f"arg{meta[0]}[{', '.join(str(z) for z in meta[1])}]"
        elif op=='cast': text=f"I.cast({ns[0]}, I.{'f32' if t=='float' else 'f16'})"
        elif op=='math': text=f'I.{meta}({ns[0]})'
        elif op=='neg': text=f'(-{ns[0]})'
        elif op=='max': text=f'I.maximum_num({ns[0]}, {ns[1]})'
        elif op=='binary': text=f'({ns[0]} {meta} {ns[1]})'
        elif op=='select': text=f'({ns[1]} if {ns[0]} else {ns[2]})'
        else: need(False,'invalid byte SIMT graph operation',op=op)
        lines.append(indent+f'v{i} = {text}')
    lines.append(indent+f'for col in I.parallel(arg{out}.dim({rank-1})):')
    for s,vs in stores.items():
        text=select_ranges('col',((j+1,f'v{r.id}') for j,r in enumerate(vs)))
        lines.append(indent+'    '+f"arg{s}[{', '.join(coords)}] = {text}")
    return '\n'.join(lines)+'\n'


def capture(parsed, context, registry):
    from ._byte_driver import capture_with
    return capture_with(parsed, context, registry, Interpreter)


def register(registry):
    registry.stage('cuda.byte_simt', 'cuda_ast', 'pointwise', capture)
    registry.stage('intentdsl.byte_simt', 'pointwise', 'intentdsl_source', emit)
