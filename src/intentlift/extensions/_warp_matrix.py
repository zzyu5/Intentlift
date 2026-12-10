"""Warp matrix transfers and typed m16n8k16 scalar dependency semantics."""
import re
from . import _byte_simt as B
from ._cuda_ast import callee,callee_declaration,qual_type,source_spelling,children

def warps(it,active):
    B.need(not it.branch and all((l//32*32+q) in active for l in active for q in range(32)),'matrix instruction requires complete warps')

def statement(it,x,active):
    if x.get('kind')!='CallExpr': return False
    f,args=callee(x); d=callee_declaration(f); name=d['name']
    if name=='mma_sync':
        spell=source_spelling(f).decode('latin-1')
        B.need(re.fullmatch(r'tl::mma_sync<tl::DataType::kFloat16,tl::DataType::kFloat16,tl::DataType::kFloat32,16,8,16,false,true(?:,false)?>',spell) and len(args)==3,'unsupported MMA configuration',spelling=spell,signature=qual_type(d))
        # The dispatcher declaration must agree with the selected template.
        stem='typename detail::MmaDispatcher<(DataType)12, (DataType)12, (DataType)15, 16, 8, 16, false, true, false>::'
        expected='void ('+stem+'CRegType *, const '+stem+'ARegType *, const '+stem+'BRegType *)'
        B.need(qual_type(d)==expected,'MMA dispatcher register signature mismatch',signature=qual_type(d))
        warps(it,active); ptrs={}
        for l in active:
            ps=[]
            for j,a in enumerate(args):
                cs=children(a); target='float *' if j==0 else 'unsigned int *'; source='float *' if j==0 else 'half_t *'
                B.need(a.get('kind')=='CXXReinterpretCastExpr' and a.get('castKind')==('NoOp' if j==0 else 'BitCast') and B.ty(a)==target and len(cs)==1 and B.ty(cs[0])==source,'MMA operand pointer conversion mismatch',node_kind=a.get('kind'),cast_kind=a.get('castKind'))
                p=it.val(cs[0],l)
                B.need(isinstance(p,B.P) and p.typ==source[:-2] and p.slot not in it.shared and type(p.slot) is not int and p.off%4==0,'MMA operand must be aligned private register storage')
                it.bounds(p,(16,16,8)[j]); ps.append(p)
            ptrs[l]=ps
        results={}
        for warp in sorted({l//32*32 for l in active}):
            A={}; C={}; D={}
            for q in range(32):
                l=warp+q; g,t=q//4,q%4; cp,ap,bp=ptrs[l]
                for i in range(8): A[g+8*((i//2)%2),2*t+i%2+8*(i//4)]=it.unpack(it.getraw(B.P(ap.slot,ap.off+2*i,'half_t'),l,2),'half_t')
                for i in range(4): C[2*t+i%2+8*(i//2),g]=it.unpack(it.getraw(B.P(bp.slot,bp.off+2*i,'half_t'),l,2),'half_t')
                for i in range(4): D[g+8*(i//2),2*t+i%2]=it.unpack(it.getraw(B.P(cp.slot,cp.off+4*i,'float'),l,4),'float')
            for q in range(32):
                l=warp+q; g,t=q//4,q%4; vs=[]
                for i in range(4):
                    row,col=g+8*(i//2),2*t+i%2
                    vs.append(it.g.node('dot16','float',args=(D[row,col],)+tuple(A[row,k] for k in range(16))+tuple(C[k,col] for k in range(16))))
                results[l]=B.Raw(tuple(c for v in vs for c in it.pack(v,'float').cells))
        for l,v in results.items(): it.putraw(ptrs[l][0],l,v)
        return True
    m=re.fullmatch(r'ptx_ldmatrix_x([124])(_trans)?',name)
    if not m: return False
    B.need(qual_type(d)=='void (const void *const, void *const)' and len(args)==2 and all(B.ty(a)=='void *' for a in args) and source_spelling(f).decode('latin-1')=='tl::'+name,'matrix load declaration mismatch',signature=qual_type(d))
    warps(it,active)
    count=int(m[1]); trans=bool(m[2]); ptrs={l:tuple(it.val(a,l) for a in args) for l in active}
    for src,dst in ptrs.values():
        B.need(isinstance(src,B.P) and src.slot in it.shared and src.off%16==0 and isinstance(dst,B.P) and dst.slot not in it.shared and type(dst.slot) is not int and dst.off%4==0,'matrix load address spaces or alignment')
        it.bounds(dst,count*4)
    values={}
    for l in active:
        warp=l//32*32; lane=l%32; cells=[]
        for matrix in range(count):
            for i in range(2):
                row,col=lane//4,2*(lane%4)+i
                if trans: row,col=col,row
                p=ptrs[warp+8*matrix+row][0]
                cells.extend(it.getraw(B.P(p.slot,p.off+2*col,'half_t'),l,2).cells)
        values[l]=B.Raw(tuple(cells))
    for l,raw in values.items(): it.putraw(ptrs[l][1],l,raw)
    return True

class ValueMixin:
    def val(self,x,l):
        if x.get('kind')=='CallExpr':
            f,args=callee(x); d=callee_declaration(f)
            if d['name']=='run':
                spell=source_spelling(f).decode('latin-1')
                m=re.fullmatch(r'tl::AllReduce<tl::(SumOp|MaxOp),(2|4|8|16|32),1,0,tl::NamedBarrier<(\d+)>>::run',spell)
                if m and B.ty(x)=='float':
                    B.need(qual_type(d)=='float (float, float *)' and len(args)==2 and B.ty(args[0])=='float','warp reduction signature mismatch',signature=qual_type(d))
                    z=children(args[1]); B.need(args[1].get('kind')=='CXXDefaultArgExpr' and len(z)==1 and z[0].get('castKind')=='NullToPointer' and len(children(z[0]))==1 and children(z[0])[0].get('kind')=='CXXNullPtrLiteralExpr','warp reduction non-null scratch')
                    w=int(m[2]); B.need(int(m[3])==self.c['block'][0] and not self.branch and all((a^q) in self.active for a in self.active for q in range(w)),'incomplete warp reduction domain')
                    key=id(x)
                    if key not in self.cache:
                        vs={a:self.val(args[0],a) for a in self.active}; delta=w//2
                        while delta:
                            vs={a:self.g.maximum(vs[a],vs[a^delta],'float') if m[1]=='MaxOp' else self.g.node('binary','float','+',(vs[a],vs[a^delta])) for a in self.active}; delta//=2
                        self.cache[key]=vs
                    return self.cache[key][l]
        return super().val(x,l)
