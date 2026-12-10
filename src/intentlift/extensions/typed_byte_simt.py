"""Typed byte SIMT operations composed with warp matrix instructions."""
from . import _byte_simt as B
from . import async_members, _warp_matrix, _matrix_store, _byte_rows_emit
from intentlift.core.errors import LiftError
from ._cuda_ast import children, qual_type, callee, callee_declaration, source_spelling
from ._byte_driver import capture_with

class Interpreter(_warp_matrix.ValueMixin, B.Interpreter):
    def getraw(self,p,l,n):
        raw=super().getraw(p,l,n)
        B.need(all(c is not None for c in raw.cells),'read of default-initialized packed bytes',slot=p.slot,address=p.off)
        return raw

    def val(self,x,l):
        k=x.get('kind'); cs=children(x); t=B.ty(x)
        if k in {'CStyleCastExpr','CXXFunctionalCastExpr'} and x.get('castKind')=='ConstructorConversion' and t=='half_t':
            B.need(len(cs)==1 and B.ty(cs[0])=='half_t' and cs[0].get('kind')=='CXXConstructExpr','half constructor wrapper mismatch')
            return self.val(cs[0],l)
        if k=='CXXConstructExpr' and t in B.TYPES:
            sig=x.get('ctorType',{}).get('qualType')
            if not cs and sig=='void () noexcept': return B.Raw((None,)*B.TYPES[t][0])
            if t=='half_t' and sig=='void (float)' and len(cs)==1 and B.ty(cs[0])=='float': return self.g.node('cast','half_t',args=(self.val(cs[0],l),))
            B.need(len(cs)==1 and B.ty(cs[0])==t and sig in {f'void (const {t} &) noexcept',f'void ({t} &&) noexcept'},'unsupported packed copy constructor',signature=sig,dtype=t)
            return self.val(cs[0],l)
        if k=='ImplicitCastExpr' and x.get('castKind')=='NoOp' and t=='cutlass::half_t':
            B.need(len(cs)==1 and B.ty(cs[0])=='half_t' and cs[0].get('type',{}).get('desugaredQualType')=='cutlass::half_t','unproved CUTLASS typedef equivalence',result_type=t)
            return self.val(cs[0],l)
        if k=='CXXMemberCallExpr':
            B.need(t=='float' and len(cs)==1 and cs[0].get('kind')=='MemberExpr' and cs[0].get('name')=='operator float' and len(children(cs[0]))==1,'unsupported typed byte member conversion')
            receiver=children(cs[0])[0]
            B.need(B.ty(receiver) in {'half_t','cutlass::half_t'},'unsupported member conversion receiver',dtype=B.ty(receiver))
            v=self.val(receiver,l); B.need(self.g.dtype(v)=='half_t','typed byte member operand dtype')
            return self.g.node('cast','float',args=(v,))
        return super().val(x,l)

    def statement(self,x,active):
        if not active: return
        if _warp_matrix.statement(self,x,active) or _matrix_store.statement(self,x,active): return
        if x.get('kind')=='CXXOperatorCallExpr':
            f,args=callee(x); d=callee_declaration(f)
            if args and B.ty(args[0])=='__nv_bfloat162':
                B.need(d['name']=='operator=' and len(args)==2 and B.ty(args[1])=='__nv_bfloat162' and qual_type(d) in {'__nv_bfloat162 &(__nv_bfloat162 &&)','__nv_bfloat162 &(const __nv_bfloat162 &)'},'unsupported BF16 packed assignment',signature=qual_type(d))
                vals={l:self.val(args[1],l) for l in active}
                for l in active: self.store(args[0],l,vals[l])
                return
            if args and B.ty(args[0])=='half2':
                B.need(d['name']=='operator=' and len(args)==2 and B.ty(args[1])=='__half2' and args[0].get('type',{}).get('desugaredQualType')=='__half2' and qual_type(d)=='__half2 &(const __half2 &&)','unsupported alias half2 assignment',signature=qual_type(d))
                vals={l:self.val(args[1],l) for l in active}
                for l in active: self.store(args[0],l,vals[l])
                return
        if x.get('kind')=='CallExpr':
            f,args=callee(x); d=callee_declaration(f)
            if d['name']=='store_global_256':
                B.need(source_spelling(f).decode('latin-1')=='tl::store_global_256' and len(args)==2 and B.ty(args[0])=='void *' and B.ty(args[1])=='ulonglong4' and qual_type(d)=='void (void *, const ulonglong4 &)','packed global reference store signature',signature=qual_type(d))
                for l in active:
                    p=self.val(args[0],l); v=self.val(args[1],l)
                    B.need(isinstance(p, B.P) and type(p.slot) is int and p.off % 32 == 0,'packed global store address space and 32-byte alignment')
                    self.putraw(p,l,self.pack(v,'ulonglong4'))
                return
        return super().statement(x,active)


def capture(parsed,context,registry):
    try: return capture_with(parsed, context, registry, Interpreter)
    except LiftError as error:
        if error.kind != 'capability_missing': raise
        try: return async_members.capture(parsed, context, registry)
        except LiftError as fallback_error:
            if fallback_error.kind != 'capability_missing': raise
            raise error from fallback_error


def register(registry):
    registry.stage('cuda.typed_byte_simt','cuda_ast','pointwise',capture)
    registry.stage('intentdsl.typed_byte_simt','pointwise','intentdsl_source',_byte_rows_emit.emit)
