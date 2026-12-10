"""Typed control and CUTLASS half scalar semantics for staged SIMT."""
import math
from . import simt_members as S
from ._cuda_ast import children, walk, qual_type, callee, callee_declaration
need=S.need
ty=S.ty
Ptr=S.Ptr
class Interpreter(S.Interpreter):
    def pointer_type(self,t):
        return ('half_t',1) if t=='half_t *' else super().pointer_type(t)
    def val(self,x,lane):
        k=x.get('kind');cs=children(x);t=ty(x)
        if k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id')
            if key in self.bindings:
                s=self.bindings[key];return Ptr(s,0,1,{'f16':'half_t','f32':'float'}[self.abi[s]['dtype']])
        if k=='PseudoObjectExpr':
            refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind')=='DeclRefExpr'};names={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
            need(len(refs)==len(names)==1,'ambiguous launch binding');name,dt=next(iter(refs));axis=next(iter(names))
            launch={'blockIdx':self.bc,'threadIdx':(lane,0,0),'blockDim':tuple(self.c['block']),'gridDim':tuple(self.c['grid'])}
            need(name in launch and dt=='const __cuda_builtin_'+name+'_t' and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'invalid launch binding');return launch[name]['xyz'.index(axis[-1])]
        if k=='UnaryOperator' and x.get('opcode')=='&':
            z=cs[0]
            while z.get('kind')=='ParenExpr':z=children(z)[0]
            if z.get('kind')=='ArraySubscriptExpr':
                base,index=children(z);p=self.val(base,lane);need(isinstance(p,Ptr) and ty(z)==p.base and p.width==1,'address type must preserve scalar provenance');return Ptr(p.slot,p.offset+self.integer(self.val(index,lane)),1,p.base)
            kind,p=self.loc(z,lane);need(kind in {'memory','shared'},'address needs storage');return p
        if k in {'ImplicitCastExpr','CStyleCastExpr','CXXFunctionalCastExpr'}:
            ck=x.get('castKind');need(len(cs)==1,'cast arity')
            if ck=='NoOp' and t=='cutlass::half_t' and ty(cs[0])=='half_t':
                need(cs[0].get('type',{}).get('desugaredQualType')=='cutlass::half_t','unproved half typedef equivalence');return self.val(cs[0],lane)
            if ck=='ArrayToPointerDecay' and ty(cs[0])=='unsigned char[]':
                v=self.val(cs[0],lane);need(isinstance(v,Ptr) and v.slot in self.shared_ids,'unbound shared decay');return v
            if ck=='BitCast':
                v=self.val(cs[0],lane)
                if t=='void *' and isinstance(v,Ptr):
                    need(ty(cs[0])=='half_t *' and v.base=='half_t','async void pointer must retain half provenance');return v
                if isinstance(v,Ptr) and v.slot in self.shared_ids:
                    need((ty(cs[0]),t)==('unsigned char *','half_t *') and v.offset==0,'shared alias cast must establish half layout at byte origin',source_type=ty(cs[0]),result_type=t,address=v.offset);return Ptr(v.slot,0,1,'half_t')
            if ck in {'ConstructorConversion','UserDefinedConversion'}:
                need((ck=='ConstructorConversion' and t=='half_t' and cs[0].get('kind')=='CXXConstructExpr' and ty(cs[0])==t) or (ck=='UserDefinedConversion' and t=='float' and cs[0].get('kind')=='CXXMemberCallExpr' and ty(cs[0])==t),'unsupported user conversion',cast_kind=ck,source_type=ty(cs[0]),result_type=t);return self.val(cs[0],lane)
        if k=='CXXConstructExpr' and t=='half_t':
            sig=x.get('ctorType',{}).get('qualType')
            if not cs:
                need(sig=='void () noexcept','unsupported half default constructor',signature=sig);return None
            need(len(cs)==1,'half constructor arity')
            if ty(cs[0])=='half_t':
                need(sig in {'void (const half_t &) noexcept','void (const half_t &)','void (half_t &&) noexcept'},'unsupported half copy',signature=sig);return self.val(cs[0],lane)
            need(ty(cs[0])=='float' and sig=='void (float)','unsupported half narrowing',signature=sig)
            v=self.g.ref(self.val(cs[0],lane));op,dt,m,args=self.g.nodes[v.id]
            if op=='const' and dt=='float' and m==0.0 and math.copysign(1.0,m)>0:return self.g.node('zero','half_t')
            return self.g.node('cast','half_t',args=(v,))
        if k=='CXXMemberCallExpr' and t=='float':
            need(len(cs)==1 and cs[0].get('kind')=='MemberExpr' and cs[0].get('name')=='operator float' and len(children(cs[0]))==1,'unsupported half widening');receiver=children(cs[0])[0]
            need(ty(receiver) in {'half_t','cutlass::half_t'},'unsupported half conversion receiver',source_type=ty(receiver));v=self.val(receiver,lane);need(self.g.dtype(v)=='half_t','half widening value dtype');return self.g.node('cast','float',args=(self.g.ref(v),))
        if k=='BinaryOperator' and x.get('opcode') in {'&&','||'}:
            a=self.integer(self.val(cs[0],lane));op=x['opcode'];return bool(self.integer(self.val(cs[1],lane))) if (a if op=='&&' else not a) else bool(a)
        if k=='BinaryOperator' and x.get('opcode')=='/' and t in {'int','unsigned int'}:
            a,b=(self.integer(self.val(z,lane)) for z in cs);need(a>=0 and b>0,'integer division domain');return self.checked(a//b,t)
        return super().val(x,lane)
    def statement(self,x,active):
        k=x.get('kind');cs=children(x)
        if not active:return
        if k=='DeclStmt':
            for d in cs:
                t=ty(d)
                if any(z.get('kind')=='CUDASharedAttr' for z in children(d)):
                    need(t == 'unsigned char[]' and d.get('storageClass') == 'extern',
                         'unsupported shared declaration', dtype=t)
                    region = ('dynamic_shared',)
                    self.shared_ids.add(region)
                    for lane in active:
                        self.env[lane][d['id']] = Ptr(region, 0, 1, 'unsigned char')
                elif t in {'bool','half_t'}:
                    init=children(d);need(len(init)<=1 and not d.get('storageClass'),'unsupported typed local')
                    for l in active:self.env[l][d['id']]=self.val(init[0],l) if init else None
                else:super().statement({'kind':'DeclStmt','inner':[d]},active)
            return
        if k=='CXXOperatorCallExpr':
            f,args=callee(x);d=callee_declaration(f)
            if args and ty(args[0])=='half_t':
                need(d['name']=='operator=' and len(args)==2 and ty(args[1])=='half_t' and qual_type(d) in {'half_t &(const half_t &) noexcept','half_t &(const half_t &)','half_t &(half_t &&) noexcept'},'unsupported half assignment',signature=qual_type(d));vals={l:self.val(args[1],l) for l in active}
                for l in active:self.store(args[0],l,vals[l])
                return
        return super().statement(x,active)
