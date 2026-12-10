"""Bounded block-synchronous scalar memory lowering, preserving typed DAGs."""
import math
from . import simt_members as S
from ._cuda_ast import children, walk, callee, callee_declaration, qual_type, source_spelling
from ._dsl_emit import parallel_headers, select_ranges
need=S.need
ty=S.ty

def canonical(x):
    return x.get('type',{}).get('desugaredQualType',qual_type(x)).removeprefix('const ').strip()

class Interpreter(S.Interpreter):
    def __init__(self,parsed,abi,ps):
        super().__init__(parsed,abi,ps)
        self.functions=parsed.get('device_functions',{})
        self.shared={};self.readers={};self.writers={}
    def shared_ptr(self,x):
        cs=children(x)
        need(len(cs)==1 and cs[0].get('kind')=='MemberExpr','shared conversion receiver')
        member=cs[0]; key=member.get('referencedMemberDecl');fn=self.functions.get(key)
        need(fn is not None and fn.get('kind')=='CXXConversionDecl' and qual_type(fn)=='float *()','shared conversion definition missing')
        body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),{})
        ss=children(body)
        need(len(ss)==2 and ss[0].get('kind')=='DeclStmt' and ss[1].get('kind')=='ReturnStmt','shared conversion must only return allocation')
        ds=children(ss[0]);rs=children(ss[1])
        need(len(ds)==1 and ds[0].get('kind')=='VarDecl' and ty(ds[0])=='int[]' and ds[0].get('storageClass')=='extern' and [z.get('kind') for z in children(ds[0])]==['CUDASharedAttr'],'shared conversion allocation')
        need(len(rs)==1,'shared conversion return arity');r=rs[0];cc=children(r)
        need(r.get('kind')=='CStyleCastExpr' and r.get('castKind')=='BitCast' and ty(r)=='float *' and len(cc)==1,'shared return bitcast')
        decay=cc[0];cc=children(decay)
        need(decay.get('kind')=='ImplicitCastExpr' and decay.get('castKind')=='ArrayToPointerDecay' and ty(decay)=='int *' and len(cc)==1 and cc[0].get('kind')=='DeclRefExpr' and cc[0].get('referencedDecl',{}).get('id')==ds[0]['id'],'shared return allocation binding')
        # Receiver is a stateless aggregate temporary; no constructor effects.
        recv=children(member)
        need(len(recv)==1 and recv[0].get('kind')=='MaterializeTemporaryExpr','shared temporary receiver')
        ctor=children(recv[0]);need(len(ctor)==1 and ctor[0].get('kind')=='CXXTemporaryObjectExpr' and ctor[0].get('ctorType',{}).get('qualType')=='void () noexcept' and not children(ctor[0]),'shared receiver constructor')
        n=self.c['shared_mem'];need(type(n)is int and n>0 and n%4==0,'shared byte extent')
        slot=('dynamic_shared',);self.arrays[slot]=('float',n//4)
        return S.Ptr(slot,0,1,'float')
    def val(self,x,l):
        k=x.get('kind');cs=children(x)
        if k=='ImplicitCastExpr' and x.get('castKind')=='NoOp' and canonical(x)=='cooperative_groups::__v1::thread_block':
            need(len(cs)==1 and canonical(cs[0])==canonical(x),'block group alias wrapper');return self.val(cs[0],l)
        if k=='CXXMemberCallExpr' and ty(x)=='float *':return self.shared_ptr(x)
        if k=='ImplicitCastExpr' and x.get('castKind')=='UserDefinedConversion':
            need(len(cs)==1 and cs[0].get('kind')=='CXXMemberCallExpr' and ty(cs[0])==ty(x)=='float *','shared user conversion');return self.val(cs[0],l)
        if k=='ImplicitCastExpr' and x.get('castKind')=='IntegralToFloating':
            need(len(cs)==1 and ty(x)=='float' and ty(cs[0]) in {'int','unsigned int'},'integer float conversion');v=self.integer(self.val(cs[0],l));need(abs(v)<=1<<24,'exact integer float constant');return self.g.node('const','float',float(v))
        if k=='BinaryOperator' and x.get('opcode')=='=':
            # Built-in scalar assignment is also a value expression. Keep the
            # effect in the lane environment, then forward the assigned value.
            # Memory destinations are deliberately left to statement lowering
            # so per-lane evaluation cannot introduce cross-lane memory effects.
            need(len(cs)==2 and ty(x) in {'float','int','unsigned int'} and ty(cs[0])==ty(cs[1])==ty(x),'scalar assignment expression types',operand_types=[ty(z) for z in cs],result_type=ty(x))
            need(cs[0].get('kind')=='DeclRefExpr' and self.loc(cs[0],l)[0]=='scalar','assignment expression requires private scalar destination')
            v=self.val(cs[1],l)
            self.store(cs[0],l,v)
            return v
        if k=='ConditionalOperator':
            need(len(cs)==3,'conditional arity');c=self.integer(self.val(cs[0],l));return self.val(cs[1] if c else cs[2],l)
        if k=='CallExpr':
            f,args=callee(x);d=callee_declaration(f)
            if d['name']=='this_thread_block':
                need(not args and qual_type(d)=='thread_block ()' and canonical(x)=='cooperative_groups::__v1::thread_block' and source_spelling(f) in {b'cg::this_thread_block',b'cooperative_groups::this_thread_block'},'block group declaration');return ('block_group',)
        return super().val(x,l)
    def load(self,x,l):
        kind,p=self.loc(x,l)
        if type(p.slot)is not int and p.slot==('dynamic_shared',):
            need(p.width==1,'shared scalar read width');key=p.offset
            need(key in self.shared and self.writers.get(key,l)==l,'shared read without block synchronization',address=key)
            self.readers.setdefault(key,set()).add(l);return self.shared[key]
        return super().load(x,l)
    def store(self,x,l,v):
        kind,p=self.loc(x,l)
        if kind=='scalar' and ty(x) in {'int','unsigned int'} and type(v)is int:
            self.env[l][p]=self.checked(v,ty(x));return
        if kind=='memory' and p.slot==('dynamic_shared',):
            need(not self.branch and p.width==1 and self.g.dtype(v)=='float','shared scalar store type')
            key=p.offset;need(self.writers.get(key,l)==l and self.readers.get(key,set())<={l},'shared conflicting access without barrier',address=key)
            self.writers[key]=l;self.shared[key]=v;return
        return super().store(x,l,v)
    def statement(self,x,active):
        if not active:return
        k=x.get('kind');cs=children(x)
        if k=='DeclStmt':
            for d in cs:
                t=ty(d);init=children(d)
                if self.pointer_type(t) or canonical(d)=='cooperative_groups::__v1::thread_block':
                    need(d.get('kind')=='VarDecl' and not d.get('storageClass') and len(init)==1,'shared local initialization')
                    for l in active:
                        v=self.val(init[0],l)
                        need((isinstance(v,S.Ptr) and self.pointer_type(t)==(v.base,v.width)) if self.pointer_type(t) else v==('block_group',),'shared local type')
                        self.env[l][d['id']]=v
                else:super().statement({'kind':'DeclStmt','inner':[d]},active)
            return
        if k=='CallExpr':
            f,args=callee(x);d=callee_declaration(f)
            if d['name']=='sync':
                need(qual_type(d)=='void (const cooperative_groups::__v1::thread_block &)' and len(args)==1 and all(self.val(args[0],l)==('block_group',) for l in active) and source_spelling(f) in {b'cg::sync',b'cooperative_groups::sync'},'block sync declaration')
                need(not self.branch and active==list(range(self.c['block'][0])),'divergent block barrier')
                self.readers.clear();self.writers.clear();return
        if k=='ForStmt':
            need(len(cs)==5 and not cs[1].get('kind') and cs[0].get('kind')=='DeclStmt','bounded shared for layout');self.statement(cs[0],active)
            for count in range(1025):
                live=[l for l in active if self.integer(self.val(cs[2],l))]
                if not live:return
                need(count<1024,'bounded shared loop budget');self.statement(cs[4],live);self.statement(cs[3],live)
            return
        if k=='CompoundAssignOperator':
            op=x.get('opcode')
            if op in {'<<=', '>>='}:
                need(len(cs)==2 and ty(cs[0])==ty(x) and ty(x) in {'int','unsigned int'} and ty(cs[1]) in {'int','unsigned int'},'typed compound shift',operand_types=[ty(z) for z in cs])
                vals={}
                for l in active:
                    a=self.integer(self.val(cs[0],l)); b=self.integer(self.val(cs[1],l))
                    need(a>=0 and 0<=b<32,'shared compound shift domain',value=a,shift=b)
                    vals[l]=self.checked(a<<b if op=='<<=' else a>>b,ty(x))
                for l in active:self.store(cs[0],l,vals[l])
                return
            need(len(cs)==2 and op in {'+=','-=','*='} and ty(cs[0])==ty(cs[1])==ty(x),'typed compound assignment')
            vals={}
            for l in active:
                a=self.val(cs[0],l);b=self.val(cs[1],l);t=ty(x)
                if t in {'int','unsigned int'}:
                    a=self.integer(a);b=self.integer(b);v=a+b if op=='+=' else a-b if op=='-=' else a*b;vals[l]=self.checked(v,t)
                else:
                    need(t=='float' and self.g.dtype(a)==self.g.dtype(b)=='float','compound floating operands');vals[l]=self.g.node('binary','float',op[0],(a,b))
            for l in active:self.store(cs[0],l,vals[l])
            return
        return super().statement(x,active)

def capture(parsed):
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function'];ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']
    if not abi or len(ps)!=len(abi):return None
    for p,a in zip(ps,abi):
        if a['dtype']!='f32' or a['mode'] not in {'input','output'} or ty(p)!='float *' or not 1<=len(a['shape'])<=4 or any(type(n)is not int or n<=0 for n in a['shape']) or a['mode']=='output' and qual_type(p).startswith('const '):return None
    outs=[i for i,a in enumerate(abi) if a['mode']=='output']
    if len(outs)!=1 or c['shared_mem']<=0:return None
    if c['grid'][1:]!=[1,1] or c['block'][1:]!=[1,1] or any(type(n)is not int or n<=0 for n in c['grid']+c['block']) or c['block'][0]>1024 or c['grid'][0]*c['block'][0]>4096:return None
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None:return None
    it=Interpreter(parsed,abi,ps)
    for bx in range(c['grid'][0]):
        it.bx=bx;it.env=[{} for _ in range(c['block'][0])];it.shared={};it.readers={};it.writers={}
        it.statement(body,list(range(c['block'][0])))
    s=outs[0];n=math.prod(abi[s]['shape']);need(n<=4096 and sorted(it.writes)==[(s,i) for i in range(n)],'shared output exact coverage',actual=len(it.writes),expected=n)
    return {'parameters':abi,'shape':tuple(abi[s]['shape']),'store':s,'expression':{'op':'block_scalar_ssa','nodes':it.g.nodes,'values':[it.writes[s,i] for i in range(n)]}}

def emit(p):
    abi=p['parameters'];s=p['store'];shape=p['shape'];e=p['expression'];coords=tuple('c'+str(i) for i in range(len(shape)));indent='    '*(len(shape)+1)
    anns=', '.join(f"arg{i}: I.{'In' if a['mode']=='input' else 'Out'}[I.f32, {tuple(a['shape'])}]" for i,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*parallel_headers('arg'+str(s),coords)]
    live=set()
    def visit(r):
        if r.id in live:return
        live.add(r.id)
        for a in e['nodes'][r.id][3]:visit(a)
    for r in e['values']:visit(r)
    for i,(op,t,meta,args) in enumerate(e['nodes']):
        if i not in live:continue
        if op=='read':
            slot,off=meta;dims=abi[slot]['shape'];subs=[str(off//math.prod(dims[j+1:])%d) for j,d in enumerate(dims)];text=f"arg{slot}[{', '.join(subs)}]"
        elif op=='const':need(t=='float','shared emitted constant dtype');text=f'I.f32({meta!r})'
        elif op=='binary':text=f'(v{args[0].id} {meta} v{args[1].id})'
        elif op=='neg':text=f'(-v{args[0].id})'
        else:need(False,'unsupported shared emission',op=op)
        lines.append(indent+f'v{i} = {text}')
    linear=' + '.join(f'{co} * {math.prod(shape[j+1:])}' for j,co in enumerate(coords))
    text=select_ranges('('+linear+')',[(i+1,f'v{r.id}') for i,r in enumerate(e['values'])])
    lines.append(indent+f"arg{s}[{', '.join(coords)}] = {text}")
    return '\n'.join(lines)+'\n'
