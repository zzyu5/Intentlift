"""Inverse warp matrix layout and explicit half packing at store uses."""
import re
from . import _byte_simt as B
from ._cuda_ast import callee,callee_declaration,children,qual_type,source_spelling
from ._warp_matrix import warps

def packed(it,x,l):
    # int32_t reference materializes the uint32 bit pattern; retain all bits.
    z=children(x)
    B.need(x.get('kind')=='MaterializeTemporaryExpr' and B.ty(x)=='int32_t' and x.get('type',{}).get('desugaredQualType')=='const int' and len(z)==1,'matrix packed temporary reference type')
    x=z[0]; z=children(x)
    B.need(x.get('kind')=='ImplicitCastExpr' and x.get('castKind')=='IntegralCast' and B.ty(x)=='int32_t' and len(z)==1 and B.ty(z[0])=='unsigned int','matrix packed signed conversion')
    x=z[0]; B.need(x.get('kind')=='CallExpr','matrix store register producer',node_kind=x.get('kind'))
    f,args=callee(x); d=callee_declaration(f)
    B.need(d['name']=='__pack_half2' and qual_type(d)=='unsigned int (const half_t, const half_t)' and len(args)==2 and all(B.ty(a)=='half_t' for a in args),'matrix half packing overload',signature=qual_type(d))
    return B.Raw(tuple(c for a in args for c in it.pack(it.val(a,l),'half_t').cells))

def statement(it,x,active):
    if x.get('kind')!='CallExpr': return False
    f,args=callee(x); d=callee_declaration(f); m=re.fullmatch(r'ptx_stmatrix_x([124])(_trans)?',d['name'])
    if not m: return False
    n=int(m[1]); trans=bool(m[2]); warps(it,active)
    B.need(source_spelling(f).decode('latin-1')=='tl::'+d['name'] and len(args)==n+1 and qual_type(d)=='void (const void *const'+', const int32_t &'*n+')' and B.ty(args[0])=='void *','matrix store declaration mismatch',signature=qual_type(d))
    ps={l:it.val(args[0],l) for l in active}; values={l:[packed(it,a,l) for a in args[1:]] for l in active}
    for p in ps.values(): B.need(isinstance(p,B.P) and p.slot in it.shared and p.off%16==0,'matrix store shared address alignment')
    for l in active:
        warp=l//32*32; q=l%32
        for matrix in range(n):
            for i in range(2):
                row,col=q//4,2*(q%4)+i
                if trans: row,col=col,row
                p=ps[warp+matrix*8+row]
                it.putraw(B.P(p.slot,p.off+2*col,'half_t'),l,B.Raw(values[l][matrix].cells[2*i:2*i+2]))
    return True
