"""Bounded instruction-level BF16 byte/warp lowering with full-launch proof."""
import math
import re
from . import _byte_simt as B
from . import typed_byte_simt as T
from . import bf16_pointwise, const_grid_locals
from ._cuda_ast import children, walk, qual_type, callee, callee_declaration, source_spelling
from ._dsl_emit import parallel_headers
need=B.need
ty=B.ty
B.TYPES.update({'bfloat16_t':(2,'bfloat16_t',1),'__nv_bfloat162':(4,'bfloat16_t',2),'uint1':(4,None,0),'unsigned int':(4,None,0)})

class Interpreter(T.Interpreter):
    def __init__(self,*args):
        super().__init__(*args); self.block_index=(0,0,0)

    def getraw(self,p,l,n):
        if type(p.slot) is not int: return super().getraw(p,l,n)
        self.bounds(p,n)
        need(self.abi[p.slot]['mode']=='input' and p.off%2==n%2==0,'warp input direction or alignment')
        cells=[]
        for off in range(p.off,p.off+n,2):
            v=self.g.node('read','bfloat16_t',(p.slot,off//2)); cells.extend(((v,0,'bfloat16_t'),(v,1,'bfloat16_t')))
        return B.Raw(tuple(cells))

    def putraw(self,p,l,raw):
        if type(p.slot) is not int: return super().putraw(p,l,raw)
        n=len(raw.cells); self.bounds(p,n)
        need(not self.branch and self.abi[p.slot]['mode']=='output' and p.off%2==n%2==0,'warp output direction or alignment')
        for i in range(0,n,2):
            v=self.unpack(B.Raw(raw.cells[i:i+2]),'bfloat16_t'); key=(p.slot,(p.off+i)//2)
            need(key not in self.writes,'warp duplicate output owner',slot=p.slot,address=key[1]); self.writes[key]=v

    def val(self,x,l):
        k=x.get('kind'); cs=children(x); t=ty(x)
        if k=='DeclRefExpr' and x.get('referencedDecl',{}).get('id') in self.bindings:
            return B.P(self.bindings[x['referencedDecl']['id']],0,'bfloat16_t')
        if k=='PseudoObjectExpr':
            refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind')=='DeclRefExpr'}
            members={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
            need(len(refs)==len(members)==1,'ambiguous warp launch builtin')
            name,dt=next(iter(refs)); axis=next(iter(members))
            launch={'threadIdx':(l,0,0),'blockIdx':self.block_index,'blockDim':tuple(self.c['block']),'gridDim':tuple(self.c['grid'])}
            need(name in launch and dt=='const __cuda_builtin_'+name+'_t' and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'unbound warp launch builtin')
            return launch[name]['xyz'.index(axis[-1])]
        if k=='CXXReinterpretCastExpr':
            ck=x.get('castKind')
            need(len(cs)==1 and ck in {'BitCast','NoOp'},'unsupported reinterpret cast',cast_kind=ck)
            p=self.val(cs[0],l); target=self.ptype(t)
            need(ck!='NoOp' or t==ty(cs[0]),'non-equivalent reinterpret NoOp',source_type=ty(cs[0]),result_type=t)
            need(isinstance(p,B.P) and target and p.off%B.TYPES[target][0]==0,'reinterpret pointer type or alignment',result_type=t)
            return B.P(p.slot,p.off,target)
        if k=='CallExpr':
            f,args=callee(x); d=callee_declaration(f)
            if d['name']=='__float22bfloat162_rn':
                need(t=='__nv_bfloat162' and qual_type(d)=='__nv_bfloat162 (const float2)' and len(args)==1 and ty(args[0])=='float2','BF16 packed conversion signature',signature=qual_type(d))
                v=self.val(args[0],l); need(isinstance(v,tuple) and len(v)==2,'BF16 conversion width')
                return tuple(self.g.node('cast','bfloat16_t',args=(z,)) for z in v)
        return super().val(x,l)

    def private(self,p,n):
        need(isinstance(p,B.P) and type(p.slot) is not int and p.slot not in self.shared,'matrix register must be private'); self.bounds(p,n)

    def statement(self,x,active):
        if not active: return
        k=x.get('kind'); cs=children(x)
        if k=='DeclStmt':
            for d in cs:
                m=re.fullmatch(r'bfloat16_t\[(\d+)\]',ty(d))
                if not m: super().statement({'kind':'DeclStmt','inner':[d]},active); continue
                init=children(d); n=int(m[1]); key=d['id']
                need(not d.get('storageClass') and 0<n<=1024 and (not init or len(init)==1 and init[0].get('kind')=='CXXConstructExpr' and init[0].get('ctorType',{}).get('qualType')=='void () noexcept' and not children(init[0])),'unsupported BF16 private initialization')
                self.extents[key]=2*n
                for l in active:
                    self.env[l][key]=B.P(key,0,'bfloat16_t')
                    for off in range(2*n): self.env[l].pop((key,off),None)
            return
        if k=='CallExpr':
            f,args=callee(x); d=callee_declaration(f); name=d['name']; sig=qual_type(d)
            if name in {'cp_async_wait','__syncthreads'}:
                need(sig=='void ()' and not args and active==list(range(self.c['block'][0])) and not self.branch,'synchronization requires full block')
                if name=='cp_async_wait':
                    m=re.fullmatch(r'tl::cp_async_wait<(\d+)>',source_spelling(f).decode('latin-1'))
                    need(m and int(m[1])<=7 and not self.pending,'async wait immediate or uncommitted group')
                    n=int(m[1]); count=max(0,len(self.groups)-n)
                    for g in self.groups[:count]: self.memory.update(g)
                    self.groups=self.groups[count:]
                else:
                    outstanding=set(self.pending)
                    for g in self.groups: outstanding.update(g)
                    self.ready={key:v for key,v in self.memory.items() if key not in outstanding}
                    self.epoch=outstanding; self.shared_reads.clear()
                return
            if name.startswith('ptx_ldmatrix_'):
                m=re.fullmatch(r'ptx_ldmatrix_x([124])(_trans)?',name)
                need(m and sig=='void (const void *const, void *const)' and len(args)==2 and ty(args[0])==ty(args[1])=='void *' and source_spelling(f).decode('latin-1')=='tl::'+name,'ldmatrix declaration',signature=sig)
                need(not self.branch and all(l^q in active for l in active for q in range(32)),'ldmatrix requires complete warps')
                w=int(m[1]); trans=bool(m[2]); src={l:self.val(args[0],l) for l in active}; dst={l:self.val(args[1],l) for l in active}
                for p in src.values(): need(isinstance(p,B.P) and p.slot in self.shared and p.off%16==0,'ldmatrix shared row alignment')
                vals={}
                for l in active:
                    lane=l%32; warp=l-lane; cells=[]
                    for matrix in range(w):
                        for j in range(2):
                            row,col=lane//4,2*(lane%4)+j
                            if trans: row,col=col,row
                            p=src[warp+8*matrix+row]
                            cells.extend(self.getraw(B.P(p.slot,p.off+2*col,'bfloat16_t'),l,2).cells)
                    vals[l]=B.Raw(tuple(cells)); self.private(dst[l],4*w)
                for l in active: self.putraw(dst[l],l,vals[l])
                return
            if name=='mma_sync':
                spelling=re.sub(r'\s+','',source_spelling(f).decode('latin-1'))
                pattern=r'tl::mma_sync<tl::DataType::kBFloat16,tl::DataType::kBFloat16,tl::DataType::kFloat32,16,8,16,false,true(?:,false)?>'
                need(re.fullmatch(pattern,spelling) and len(args)==3 and ty(args[0])=='float *' and all(ty(a)=='unsigned int *' for a in args[1:]) and sig.startswith('void ('),'unsupported MMA configuration',signature=sig,spelling=spelling)
                need(not self.branch and all(l^q in active for l in active for q in range(32)),'MMA requires complete warps')
                ptrs={l:tuple(self.val(a,l) for a in args) for l in active}; result={}
                for warp in sorted({l//32*32 for l in active}):
                    amat={}; bmat={}; acc={}
                    for lane in range(32):
                        l=warp+lane; c,a,b=ptrs[l]
                        for p,n in ((c,16),(a,16),(b,8)): self.private(p,n)
                        av=tuple(self.unpack(self.getraw(B.P(a.slot,a.off+2*i,'bfloat16_t'),l,2),'bfloat16_t') for i in range(8))
                        bv=tuple(self.unpack(self.getraw(B.P(b.slot,b.off+2*i,'bfloat16_t'),l,2),'bfloat16_t') for i in range(4))
                        g,t=lane//4,lane%4
                        for i,v in enumerate(av): amat[g+8*((i//2)%2),2*t+i%2+8*(i//4)]=v
                        for i,v in enumerate(bv): bmat[2*t+i%2+8*(i//2),g]=v
                        for i in range(4): acc[l,i]=self.unpack(self.getraw(B.P(c.slot,c.off+4*i,'float'),l,4),'float')
                    for lane in range(32):
                        l=warp+lane; g,t=lane//4,lane%4; vs=[]
                        for i in range(4):
                            row,col=g+8*(i//2),2*t+i%2; v=acc[l,i]
                            for kk in range(16):
                                a=self.g.node('cast','float',args=(amat[row,kk],)); b=self.g.node('cast','float',args=(bmat[kk,col],))
                                p=self.g.node('binary','float','*',(a,b)); v=self.g.node('binary','float','+',(v,p))
                            vs.append(v)
                        result[l]=tuple(vs)
                for l,v in result.items(): self.putraw(ptrs[l][0],l,self.pack(v,'float4'))
                return
        return super().statement(x,active)


def capture_warp(parsed):
    c=parsed['contract']; abi=c['parameters']; fn=parsed['function']; ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']
    if not abi or len(ps)!=len(abi): return None
    for p,a in zip(ps,abi):
        if a['dtype']!='bf16' or a['mode'] not in {'input','output'} or ty(p)!='bfloat16_t *' or a['name']!=p.get('name') or len(a['shape'])!=2 or any(type(n)is not int or n<=0 for n in a['shape']) or a['mode']=='output' and qual_type(p).startswith('const '): return None
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None or not any(z.get('kind')=='CUDASharedAttr' for z in walk(body)): return None
    outs=[s for s,a in enumerate(abi) if a['mode']=='output']
    need(outs and len({tuple(abi[s]['shape']) for s in outs})==1,'warp output domains differ')
    need(all(type(n)is int and n>0 for n in c['grid']+c['block']) and c['block'][1:]==[1,1] and c['block'][0]<=1024 and math.prod(c['grid'])*c['block'][0]<=4096,'warp launch proof bound')
    it=Interpreter(parsed,abi,ps)
    for bz in range(c['grid'][2]):
        for by in range(c['grid'][1]):
            for bx in range(c['grid'][0]):
                it.block_index=(bx,by,bz); it.env=[{} for _ in range(c['block'][0])]
                it.memory={}; it.ready={}; it.epoch=set(); it.shared_reads=set(); it.groups=[]; it.pending={}
                it.statement(body,list(range(c['block'][0])))
                need(not it.groups and not it.pending,'outstanding async copies at return')
    for s in outs:
        need(sorted(off for slot,off in it.writes if slot==s)==list(range(math.prod(abi[s]['shape']))),'warp output coverage not exact',slot=s)
    rows,cols=abi[outs[0]]['shape']; graph=B.Graph(); memo={}
    # Zip the actual expression DAGs of ALL output coordinates. Leaves become
    # coordinate projections only if every address in the launch agrees.
    def normalize(ids):
        if ids in memo: return memo[ids]
        ns=[it.g.nodes[i] for i in ids]; op,t,meta,args=ns[0]
        need(all(n[0]==op and n[1]==t and len(n[3])==len(args) for n in ns),'nonuniform warp output expression')
        if op=='read':
            s=meta[0]; need(all(n[2][0]==s for n in ns),'nonuniform input binding')
            h,w=abi[s]['shape']; coords=[divmod(n[2][1],w) for n in ns]; expr=[]
            for axis in range(2):
                values=[p[axis] for p in coords]
                if all(v==values[0] for v in values): expr.append(str(values[0]))
                elif all(v==j//cols for j,v in enumerate(values)): expr.append('row')
                elif all(v==j%cols for j,v in enumerate(values)): expr.append('col')
                else: need(False,'global read has no proven coordinate projection',slot=s,axis=axis)
            op,meta='coordinate_read',(s,tuple(expr)); aa=()
        else:
            need(all(n[2]==meta for n in ns),'nonuniform warp operation metadata')
            aa=tuple(normalize(tuple(n[3][j].id for n in ns)) for j in range(len(args)))
        v=graph.node(op,t,meta,aa); memo[ids]=v; return v
    stores={s:normalize(tuple(it.writes[s,j].id for j in range(rows*cols))) for s in outs}
    return {'parameters':abi,'shape':(rows,cols),'store':outs[0],'expression':{'op':'warp_byte_ssa','nodes':graph.nodes,'stores':stores}}


def capture(parsed,context,registry):
    from .integer_members import capture_integer
    result=capture_integer(parsed)
    if result is not None: return result
    result=capture_warp(parsed)
    if result is not None: return result
    from . import _shared_scalar
    result=_shared_scalar.capture(parsed)
    if result is not None: return result
    return T.capture(const_grid_locals.run(bf16_pointwise.capture(parsed,context,registry),context,registry),context,registry)


def emit(program,context,registry):
    e=program['expression']
    if e['op']=='block_scalar_ssa':
        from . import _shared_scalar
        return _shared_scalar.emit(program)
    if e['op']=='integer_stream':
        from .integer_members import emit as emit_integer
        return emit_integer(program,context,registry)
    if e['op']!='warp_byte_ssa':
        return registry.stages['intentdsl.typed_byte_simt'].run(program, context, registry)
    abi=program['parameters']; nodes=e['nodes']; stores=e['stores']; out=program['store']
    anns=', '.join(f"arg{s}: I.{'In' if a['mode']=='input' else 'Out'}[I.{a['dtype']}, {tuple(a['shape'])}]" for s,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*parallel_headers(f'arg{out}',('row','col'))]
    for i,(op,t,meta,args) in enumerate(nodes):
        ns=[f'v{a.id}' for a in args]
        if op=='const': text=f'I.f32({meta!r})'
        elif op=='coordinate_read': text=f"arg{meta[0]}[{', '.join(meta[1])}]"
        elif op=='cast': text=f"I.cast({ns[0]}, I.{'f32' if t=='float' else 'bf16'})"
        elif op=='binary': text=f'({ns[0]} {meta} {ns[1]})'
        else: need(False,'unsupported warp emission operation',op=op)
        lines.append(f'            v{i} = {text}')
    for s,v in stores.items(): lines.append(f'            arg{s}[row, col] = v{v.id}')
    return '\n'.join(lines)+'\n'


def register(registry):
    registry.stage('cuda.warp_byte','cuda_ast','pointwise',capture)
    registry.stage('intentdsl.warp_byte','pointwise','intentdsl_source',emit)
