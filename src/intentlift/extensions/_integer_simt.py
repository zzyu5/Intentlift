"""Finite, range-proved integer SIMT values, memory and source-bound calls.

Linear forms are represented by coefficient intervals, not numerical samples.
This module does not identify algorithms or use source names for source helpers.
"""
import re
import math
import copy
from dataclasses import dataclass
from ._cuda_ast import children, walk, qual_type, callee, callee_declaration
from .simt_members import need


def typ(x):
    s=qual_type(x) or ''
    return re.sub(r'\buint32_t\b','unsigned int',s).replace('const ','').replace('volatile ','').strip()

@dataclass(frozen=True)
class Linear:
    terms: tuple=()
    const: int=0
    def scale(self,k):
        return Linear(tuple((s,a,b,c*k) for s,a,b,c in self.terms if c*k),self.const*k)
    def add(self,b):
        b=linear(b); events={}
        for s,a,z,c in self.terms+b.terms:
            events[s,a]=events.get((s,a),0)+c
            events[s,z]=events.get((s,z),0)-c
        out=[]; last={}; coeff={}
        for (s,i),d in sorted(events.items()):
            c=coeff.get(s,0)
            if c and last[s]<i:
                if out and out[-1][0]==s and out[-1][2]==last[s] and out[-1][3]==c:
                    old=out.pop(); out.append((s,old[1],i,c))
                else: out.append((s,last[s],i,c))
            coeff[s]=c+d; last[s]=i
        return Linear(tuple(out),self.const+b.const)

def linear(v):
    need(isinstance(v,Linear) or type(v) in {int,bool},'integer symbolic value required')
    return v if isinstance(v,Linear) else Linear((),int(v))

def compact(v):
    return v.const if isinstance(v,Linear) and not v.terms else v

@dataclass(frozen=True)
class Pointer:
    slot: object
    off: int
    width: int=1
    base: str='unsigned int'

@dataclass(frozen=True)
class Function:
    key: str

class Blocked(Exception): pass
class Choice(Exception):
    def __init__(self,key,values): self.key=key; self.values=values

class Machine:
    def __init__(self,parsed,abi,ps,global_memory=None,publications=None,choices=None):
        self.c=parsed['contract']; self.abi=abi; self.functions=parsed.get('device_functions',{})
        self.bindings={p['id']:i for i,p in enumerate(ps)}
        self.env=[{} for _ in range(self.c['block'][0])]
        self.shared=set(); self.extents={}; self.memory={}; self.ready={}; self.writers={}; self.readers={}
        self.global_memory=dict(global_memory or {}); self.initial=dict(self.global_memory)
        self.publications=publications; self.choices=list(choices or []); self.choice_index=0
        self.communication=set(); self.normal_reads=set(); self.normal_writes={}; self.trace=[]; self.adds=[]
        self.active=[]; self.cache={}; self.frames=[]; self.loops=[]; self.events=0; self.logical=0; self.in_poll=False
        self.poll_proofs=[]; self.references=set()

    def integer(self,v):
        v=compact(v); need(type(v) in {int,bool},'integer control requires a statically proved value',actual=str(v)[:200]); return int(v)

    def interval(self,v):
        v=linear(v); lo=hi=v.const
        for s,a,b,c in v.terms:
            r=self.abi[s].get('input_range'); need(r is not None,'symbolic integer input needs a range',slot=s)
            l,h=r; lo+=(b-a)*min(l*c,h*c); hi+=(b-a)*max(l*c,h*c)
        return lo,hi

    def checked(self,v,t):
        v=compact(v)
        if type(v) in {int,bool}:
            if t=='unsigned int': return int(v)%(1<<32)
            if t=='bool': return bool(v)
            need(t=='int' and -(1<<31)<=v<(1<<31),'undefined signed integer arithmetic',dtype=t,actual=v); return int(v)
        l,h=self.interval(v)
        need(t in {'unsigned int','int'} and (0<=l<=h<(1<<32) if t=='unsigned int' else -(1<<31)<=l<=h<(1<<31)),
             'symbolic integer operation needs a no-overflow proof',dtype=t,lower=l,upper=h)
        return v

    def binary(self,op,a,b,t):
        if op=='+': return self.checked(linear(a).add(b),t)
        if op=='-': return self.checked(linear(a).add(linear(b).scale(-1)),t)
        if op=='*':
            a=compact(a); b=compact(b)
            need(type(a) in {int,bool} or type(b) in {int,bool},'nonlinear integer expression')
            return self.checked(linear(b).scale(a) if type(a) in {int,bool} else a.scale(b),t)
        if op in {'&','|','>>','<<'} and isinstance(a,Linear) or op=='|' and isinstance(b,Linear):
            if op=='|' and not isinstance(a,Linear): a,b=b,a
            k=self.integer(b); l,h=self.interval(a)
            if op=='<<':
                need(0<=k<32,'invalid integer shift'); return self.checked(a.scale(1<<k),t)
            if op=='>>':
                need(0<=k<32 and l>=0 and all(c%(1<<k)==0 for s,x,y,c in a.terms),'right shift loses symbolic payload bits')
                return self.checked(Linear(tuple((s,x,y,c//(1<<k)) for s,x,y,c in a.terms),a.const//(1<<k)),t)
            if op=='&':
                need(k>=0 and k&(k+1)==0 and all(c%(k+1)==0 for s,x,y,c in a.terms),'mask overlaps symbolic payload')
                return a.const&k
            need(k>=0 and all(c%(1<<k.bit_length())==0 for s,x,y,c in a.terms) and a.const&k==0,'OR overlaps symbolic payload')
            return self.checked(a.add(k),t)
        a=self.integer(a); b=self.integer(b)
        if op in {'==','!=','<','<=','>','>='}:
            return {'==':a==b,'!=':a!=b,'<':a<b,'<=':a<=b,'>':a>b,'>=':a>=b}[op]
        if op in {'<<','>>'}: need(a>=0 and 0<=b<32,'undefined integer shift')
        if op in {'/','%'}: need(b>0 and a>=0,'integer quotient domain')
        if op=='/': v=a//b
        elif op=='%': v=a%b
        elif op=='&': v=a&b
        elif op=='|': v=a|b
        elif op=='^': v=a^b
        elif op=='<<': v=a<<b
        elif op=='>>': v=a>>b
        else: need(False,'unsupported integer opcode',opcode=op)
        return self.checked(v,t)

    def bound(self,p):
        n=math.prod(self.abi[p.slot]['shape']) if type(p.slot)is int else self.extents[p.slot]
        need(0<=p.off and p.off+p.width<=n and p.off%p.width==0,'integer memory range or alignment',address=p.off,width=p.width,extent=n)

    def local_load(self,p,l):
        self.bound(p); vals=[]
        for i in range(p.off,p.off+p.width):
            key=(p.slot,i)
            if p.slot in self.shared:
                if key in self.writers and self.writers[key]==l: mem=self.memory
                else:
                    need(key in self.ready,'shared value requires a block barrier',address=i)
                    mem=self.ready
                self.readers.setdefault(key,set()).add(l)
            else: mem=self.env[l]
            need(key in mem,'uninitialized integer memory',address=i,slot=str(p.slot))
            vals.append(mem[key])
        return vals[0] if p.width==1 else tuple(vals)

    def load(self,p,l,volatile=False):
        self.bound(p)
        if type(p.slot)is not int: return self.local_load(p,l)
        vs=[]
        for i in range(p.off,p.off+p.width):
            key=(p.slot,i)
            if volatile:
                self.communication.add(key)
                if self.publications is not None and key in self.publications:
                    opts=self.publications[key]
                    if self.choice_index==len(self.choices): raise Choice(key,opts)
                    v=self.choices[self.choice_index]; self.choice_index+=1
                    need(v in opts,'invalid protocol read alternative')
                else: v=self.global_memory.get(key,0)
                self.trace.append(('read',key,v))
            else:
                self.normal_reads.add(key)
                if key in self.global_memory: v=self.global_memory[key]
                else:
                    need(self.abi[p.slot]['mode'] in {'input','inout'},'reading an output-only integer view')
                    v=Linear(((p.slot,i,i+1,1),))
            vs.append(v)
        return vs[0] if p.width==1 else tuple(vs)

    def put(self,p,l,v,atomic=False):
        self.bound(p); vs=v if isinstance(v,tuple) else (v,)
        need(len(vs)==p.width,'integer vector store width')
        for i,z in zip(range(p.off,p.off+p.width),vs):
            key=(p.slot,i)
            if type(p.slot)is int:
                need(self.abi[p.slot]['mode'] in {'inout','output'},'writing an immutable integer input')
                if atomic:
                    self.communication.add(key); self.trace.append(('write',key,z))
                else:
                    need(key not in self.normal_writes,'integer output has duplicate owners',slot=p.slot,address=i)
                    self.normal_writes[key]=z
                self.global_memory[key]=z
            elif p.slot in self.shared:
                need(key not in self.writers or self.writers[key]==l,'shared write has multiple owners in an epoch',address=i)
                need(not(self.readers.get(key,set())-{l}),'shared write races another lane read',address=i)
                self.writers[key]=l; self.memory[key]=z
            else: self.env[l][key]=z

    def loc(self,x,l):
        k=x.get('kind'); cs=children(x)
        if k in {'ParenExpr','ImplicitCastExpr'}:
            need(len(cs)==1 and (k=='ParenExpr' or x.get('castKind') in {'NoOp','LValueToRValue'}),'integer lvalue wrapper')
            return self.loc(cs[0],l)
        if k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id'); v=self.env[l].get(key)
            if isinstance(v,Pointer) and (key in self.shared or key in self.references): return ('memory',v)
            return ('scalar',key)
        if k=='MemberExpr':
            need(not x.get('isArrow') and x.get('name') in 'xyzw' and typ(cs[0])=='uint4','unsupported integer member')
            kind,p=self.loc(cs[0],l); j='xyzw'.index(x['name'])
            if kind=='memory': return ('memory',Pointer(p.slot,p.off+j,1,p.base))
            return ('member',(p,j))
        if k=='ArraySubscriptExpr':
            p=self.val(cs[0],l); i=self.integer(self.val(cs[1],l)); need(isinstance(p,Pointer),'integer subscript base')
            return ('memory',Pointer(p.slot,p.off+i*p.width,p.width,p.base))
        if k=='UnaryOperator' and x.get('opcode')=='*':
            p=self.val(cs[0],l); need(isinstance(p,Pointer),'integer dereference base'); return ('memory',p)
        need(False,'unsupported integer lvalue',node_kind=k)

    def assign(self,x,l,v):
        kind,key=self.loc(x,l)
        if kind=='memory': self.put(key,l,v); return
        if kind=='member':
            name,j=key; old=list(self.env[l][name]); old[j]=v; self.env[l][name]=tuple(old); return
        self.env[l][key]=v

    def val(self,x,l):
        k=x.get('kind'); cs=children(x); t=typ(x)
        if k in {'ParenExpr','ConstantExpr','MaterializeTemporaryExpr','ExprWithCleanups'}:
            need(len(cs)==1,'integer expression wrapper'); return self.val(cs[0],l)
        if k=='SubstNonTypeTemplateParmExpr':
            need(len(cs)==2 and cs[-1].get('kind')=='IntegerLiteral','non-integral template substitution'); return self.val(cs[-1],l)
        if k in {'ImplicitCastExpr','CStyleCastExpr','CXXStaticCastExpr','CXXReinterpretCastExpr'}:
            need(len(cs)==1,'integer cast arity'); ck=x.get('castKind'); v=self.val(cs[0],l)
            if ck in {'FunctionToPointerDecay','BuiltinFnToFnPtr'}: return v
            if ck in {'NoOp','LValueToRValue'}:
                need(t==typ(cs[0]),'non-equivalent integer wrapper',cast_kind=ck,source_type=typ(cs[0]),result_type=t); return v
            if ck=='IntegralToBoolean': return bool(self.integer(v))
            if ck=='IntegralCast':
                v=compact(v)
                if type(v) in {int,bool} and t=='int': return (int(v)+(1<<31))%(1<<32)-(1<<31)
                return self.checked(v,t)
            if ck in {'ArrayToPointerDecay','BitCast'}:
                need(isinstance(v,Pointer),'integer pointer cast source'); w=4 if t=='uint4 *' else 1
                need(t in {'unsigned int *','int *','uint4 *'} and v.off%w==0,'integer pointer cast target',actual=t)
                return Pointer(v.slot,v.off,w,'int' if t=='int *' else 'unsigned int')
            need(False,'unsupported integer cast',cast_kind=ck,source_type=typ(cs[0]),result_type=t)
        if k=='CXXDefaultArgExpr':
            refs=[z.get('referencedDecl',{}) for z in walk(x) if z.get('kind')=='DeclRefExpr']
            need(t=='int' and len(refs)==1 and refs[0].get('name')=='warpSize' and refs[0].get('type',{}).get('qualType')=='const int','unbound CUDA default argument')
            return 32
        if k=='IntegerLiteral': return self.checked(int(x['value']),t)
        if k=='CXXBoolLiteralExpr': return bool(x['value'])
        if k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id')
            if key in self.bindings: return Pointer(self.bindings[key],0,1,'int')
            if key in self.functions: return Function(key)
            need(key in self.env[l] and self.env[l][key] is not None,'unbound integer declaration',declaration=key)
            v=self.env[l][key]
            if isinstance(v,Pointer) and (key in self.shared and '[' not in t or key in self.references): return self.load(v,l)
            return v
        if k=='PseudoObjectExpr':
            refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind')=='DeclRefExpr'}
            members={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
            need(len(refs)==len(members)==1,'ambiguous integer launch coordinate'); name,dt=next(iter(refs)); axis=next(iter(members))
            need(name in {'threadIdx','gridDim','blockDim'} and dt=='const __cuda_builtin_'+name+'_t' and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'physical block dependent integer launch')
            values={'threadIdx':(l,0,0),'gridDim':self.c['grid'],'blockDim':self.c['block']}
            return values[name]['xyz'.index(axis[-1])]
        if k=='ArraySubscriptExpr' or k=='MemberExpr' or k=='UnaryOperator' and x.get('opcode')=='*' and not t.startswith('void ('):
            kind,p=self.loc(x,l)
            if kind=='memory': return self.load(p,l,'volatile ' in (qual_type(x) or ''))
            if kind=='member': return self.env[l][p[0]][p[1]]
        if k=='UnaryOperator':
            op=x.get('opcode')
            if op=='*' and '(*' in typ(cs[0]): return self.val(cs[0],l)
            if op=='&':
                kind,p=self.loc(cs[0],l); need(kind=='memory','address of private scalar not supported'); return p
            if op=='!': return not self.integer(self.val(cs[0],l))
            if op=='-': return self.checked(linear(self.val(cs[0],l)).scale(-1),t)
        if k=='ConditionalOperator': return self.val(cs[1] if self.integer(self.val(cs[0],l)) else cs[2],l)
        if k=='BinaryOperator':
            op=x.get('opcode')
            if op=='&&': return bool(self.integer(self.val(cs[0],l)) and self.integer(self.val(cs[1],l)))
            if op=='||': return bool(self.integer(self.val(cs[0],l)) or self.integer(self.val(cs[1],l)))
            return self.binary(op,self.val(cs[0],l),self.val(cs[1],l),t)
        if k=='CXXConstructExpr':
            sig=x.get('ctorType',{}).get('qualType')
            need(t=='uint4' and sig in {'void (const uint4 &) noexcept','void (uint4 &&) noexcept'} and len(cs)==1 and typ(cs[0])==t,'integer vector copy constructor',signature=sig)
            return self.val(cs[0],l)
        if k=='CallExpr': return self.call(x,l)
        need(False,'unsupported integer expression',node_kind=k,dtype=t)

    def call(self,x,l):
        token=id(x)
        if token in self.cache: return self.cache[token][l]
        cs=children(x); args=cs[1:]; f=cs[0]
        while f.get('kind') in {'ImplicitCastExpr','ParenExpr'} or f.get('kind')=='UnaryOperator' and f.get('opcode')=='*': f=children(f)[0]
        key=f.get('referencedDecl',{}).get('id')
        v=self.env[l].get(key)
        if isinstance(v,Function): key=v.key
        if key in self.functions:
            fn=self.functions[key]; ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']; body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
            need(len(ps)==len(args) and body is not None and len(self.frames)<32,'integer source helper binding')
            active=list(self.active); oldcache=self.cache; vals={}
            for a,p in zip(args,ps):
                need(typ(p).removesuffix(' &')==typ(a) or typ(p)==typ(a),'integer helper actual type mismatch',expected=typ(p),actual=typ(a))
                for q in active:
                    if typ(p).endswith(' &'):
                        self.references.add(p['id'])
                        kind,z=self.loc(a,q); need(kind=='memory','integer reference actual'); vals[q,p['id']]=z
                    else: vals[q,p['id']]=self.val(a,q)
            for (q,k),z in vals.items(): self.env[q][k]=z
            frame={}; self.frames.append(frame)
            self.statement(body,active); self.frames.pop()
            result={q:frame.get(q) for q in active}
            scoped={z['id'] for z in walk(fn) if z.get('kind') in {'VarDecl','ParmVarDecl'}}
            for q in active:
                for name in list(self.env[q]):
                    if name in scoped or isinstance(name,tuple) and name[0] in scoped: self.env[q].pop(name)
            need(typ(x)=='void' or all(q in frame for q in active),'integer helper missing return')
            self.active=active; self.cache=oldcache; self.cache[token]=result
            return result[l]
        ref,args=callee(x); d=callee_declaration(ref); name=d['name']; sig=qual_type(d); t=typ(x)
        if name=='make_uint4':
            need(sig=='uint4 (unsigned int, unsigned int, unsigned int, unsigned int)' and len(args)==4 and t=='uint4','uint4 constructor signature')
            return tuple(self.val(a,l) for a in args)
        if name in {'atomicAdd','atomicExch'}:
            need(sig=='unsigned int (unsigned int *, unsigned int)' and len(args)==2 and t=='unsigned int','integer atomic signature',signature=sig)
            p=self.val(args[0],l); z=self.val(args[1],l); need(isinstance(p,Pointer) and type(p.slot)is int and p.width==1,'global scalar atomic address')
            key=(p.slot,p.off); old=self.global_memory.get(key)
            if old is None:
                r=self.abi[p.slot].get('input_range'); need(r and r[0]==r[1],'atomic initial state must be proved',slot=p.slot); old=r[0]
            if name=='atomicAdd':
                z=self.binary('+',old,z,'unsigned int'); self.adds.append((key,old,z))
            self.put(p,l,z,True); return old
        if name in {'__shfl_sync','__shfl_up_sync','__shfl_xor_sync','__all_sync','__ballot_sync'}:
            active=list(self.active); need(all(q^j in active for q in active for j in range(32)),'integer collective requires complete warps')
            need(len(args)==(4 if name.startswith('__shfl') else 2) and all(self.integer(self.val(args[0],q))==0xffffffff for q in active),'integer collective mask')
            expected=('unsigned int (unsigned int, unsigned int, unsigned int, int)' if name=='__shfl_up_sync' else 'unsigned int (unsigned int, unsigned int, int, int)') if name.startswith('__shfl') else 'int (unsigned int, int)' if name=='__all_sync' else 'unsigned int (unsigned int, int)'
            need(sig==expected,'integer collective declaration',callee=name,signature=sig,expected=expected)
            oldcache=self.cache; values={q:self.val(args[1],q) for q in active}; result={}
            for q in active:
                lane=q%32; warp=q-lane
                if name.startswith('__shfl'):
                    width=self.integer(self.val(args[3],q)); delta=self.integer(self.val(args[2],q)); need(width==32,'integer shuffle width')
                    if name=='__shfl_sync': src=delta&31
                    elif name=='__shfl_up_sync': src=lane-delta if lane>=delta else lane
                    else: src=lane^delta
                    need(0<=src<32,'integer shuffle source'); result[q]=values[warp+src]
                else:
                    flags=[bool(self.integer(values[warp+j])) for j in range(32)]
                    result[q]=int(all(flags)) if name=='__all_sync' else sum((1<<j) for j,c in enumerate(flags) if c)
            self.cache=oldcache; self.cache[token]=result; return result[l]
        if name=='__ffs':
            need(sig=='int (int)' and len(args)==1,'ffs signature'); z=self.integer(self.val(args[0],l))&0xffffffff
            return (z&-z).bit_length() if z else 0
        need(False,'unsupported integer SDK call',callee=name,signature=sig)

    def snapshot(self):
        keys=('env','memory','ready','writers','readers','global_memory','communication','normal_reads','normal_writes','trace','adds','active','cache','frames','loops','choice_index','events')
        return {k:copy.deepcopy(getattr(self,k)) for k in keys}

    def restore(self,state):
        for k,v in state.items():
            if k=='frames':
                need(len(v)==len(self.frames),'protocol frame depth changed')
                for old,new in zip(self.frames,v): old.clear(); old.update(new)
            elif k=='loops':
                self.loops=copy.deepcopy(v)
            else: setattr(self,k,copy.deepcopy(v))

    def explore_poll(self,x,active):
        initial=self.snapshot(); todo=[[]]; done=[]; examined=0; waiting=0
        body_locals={z['id'] for z in walk(x) if z.get('kind')=='VarDecl'}
        def observable(state):
            env=[{k:v for k,v in e.items() if k not in body_locals and not(isinstance(k,tuple) and k[0] in body_locals)} for e in state['env']]
            return (env,state['memory'],state['global_memory'],state['normal_writes'],[z for z in state['trace'] if z[0]=='write'])
        while todo:
            choices=todo.pop(); self.restore(initial); self.choices=choices; self.choice_index=0; self.in_poll=True
            examined+=1; need(examined<=4096,'publication state analysis budget exceeded')
            try:
                self.statement(x,active)
                done.append(self.snapshot())
            except Choice as choice:
                todo.extend(choices+[v] for v in choice.values)
            except Blocked:
                waiting+=1
            finally: self.in_poll=False
        need(done,'publication loop has no terminating ready path')
        first=observable(done[0])
        need(all(observable(s)==first for s in done),'publication loop depends on ready-state completion order',terminating_paths=len(done))
        self.restore(done[0]); self.choices=[]; self.choice_index=0
        self.poll_proofs.append((examined,len(done),waiting))

    def statement(self,x,active):
        if self.frames: active=[l for l in active if l not in self.frames[-1]]
        if self.loops: active=[l for l in active if l not in self.loops[-1]]
        if not active: return
        self.events+=len(active); need(self.events<4000000,'integer finite execution budget exceeded')
        k=x.get('kind'); cs=children(x); self.active=active; self.cache={}
        if k=='CompoundStmt':
            for z in cs: self.statement(z,active)
            return
        if k in {'AttributedStmt','ExprWithCleanups'}:
            self.statement(cs[-1],active); return
        if k=='DeclStmt':
            for d in cs:
                if d.get('kind')=='UsingDirectiveDecl': continue
                need(d.get('kind')=='VarDecl','integer local declaration kind')
                t=typ(d); attrs=[z for z in children(d) if z.get('kind','').endswith('Attr')]; init=[z for z in children(d) if z not in attrs]; key=d['id']
                m=re.fullmatch(r'(unsigned int|int|uint4)\[(\d+)\]',t)
                shared=any(z.get('kind')=='CUDASharedAttr' for z in attrs)
                if shared or m:
                    base=m[1] if m else t; n=int(m[2]) if m else 1; width=4 if base=='uint4' else 1
                    need(base in {'unsigned int','int','uint4'} and 0<n<=4096,'integer local storage type',dtype=t)
                    need(not init or m and init[0].get('kind')=='CXXConstructExpr' and not children(init[0]) and init[0].get('ctorType',{}).get('qualType')=='void () noexcept','integer local storage initializer')
                    self.extents[key]=n*width
                    if shared: self.shared.add(key)
                    for l in active: self.env[l][key]=Pointer(key,0,width,'unsigned int' if base=='uint4' else base)
                else:
                    need(len(init)<=1 and t in {'unsigned int','int','bool','uint4'},'integer scalar declaration',dtype=t)
                    values={l:self.val(init[0],l) if init else None for l in active}
                    for l,z in values.items(): self.env[l][key]=z
            return
        if k=='IfStmt':
            need(len(cs) in {2,3},'integer if structure'); cond={l:self.integer(self.val(cs[0],l)) for l in active}
            self.statement(cs[1],[l for l in active if cond[l]])
            if len(cs)==3: self.statement(cs[2],[l for l in active if not cond[l]])
            return
        if k in {'ForStmt','WhileStmt'}:
            if k=='WhileStmt' and self.publications is not None and not self.in_poll:
                self.explore_poll(x,active); return
            if k=='ForStmt':
                need(len(cs)==5 and not cs[1],'integer for structure'); self.statement(cs[0],active); cond,inc,body=cs[2:]
            else:
                need(len(cs)==2,'integer while structure'); cond,body=cs; inc=None
            self.loops.append(set()); prior=None
            locals_in_body={z['id'] for z in walk(body) if z.get('kind')=='VarDecl'}
            for step in range(2048):
                live=[l for l in active if l not in self.loops[-1] and self.integer(self.val(cond,l))]
                if not live: self.loops.pop(); return
                if k=='WhileStmt':
                    state=([{k:v for k,v in self.env[l].items() if k not in locals_in_body and not (isinstance(k,tuple) and k[0] in locals_in_body)} for l in live],dict(self.memory),dict(self.global_memory),sum(z[0]=='write' for z in self.trace),len(self.normal_writes))
                    if prior is not None and state==prior: self.loops.pop(); raise Blocked()
                    prior=state
                self.statement(body,live)
                if inc is not None: self.statement(inc,live)
            need(False,'integer loop progress not proved')
        if k=='BreakStmt':
            need(bool(self.loops),'break outside integer loop'); self.loops[-1].update(active); return
        if k=='ReturnStmt':
            need(bool(self.frames),'entry return unsupported'); vals={l:self.val(cs[0],l) if cs else None for l in active}; self.frames[-1].update(vals); return
        if k=='GCCAsmStmt':
            src=x.get('source_text',''); need(re.fullmatch(r'asm\s*\(\s*"mov\.u32 %0, %%laneid;"\s*:\s*"=r"\s*\(\w+\)\s*\)',src) and len(cs)==1 and typ(cs[0])=='unsigned int','unsupported integer assembly',asm_source=src)
            for l in active: self.assign(cs[0],l,l%32)
            return
        if k=='UnaryOperator' and x.get('opcode') in {'++','--'}:
            for l in active: self.assign(cs[0],l,self.binary('+' if x['opcode']=='++' else '-',self.val(cs[0],l),1,typ(cs[0])))
            return
        if k=='BinaryOperator' and x.get('opcode')==',':
            for z in cs: self.statement(z,active)
            return
        if k=='BinaryOperator' and x.get('opcode')=='=' or k=='CompoundAssignOperator':
            op=x.get('opcode'); vals={l:self.val(cs[1],l) for l in active}
            if op!='=': vals={l:self.binary(op[:-1],self.val(cs[0],l),v,typ(cs[0])) for l,v in vals.items()}
            for l,v in vals.items(): self.assign(cs[0],l,v)
            return
        if k=='CXXOperatorCallExpr':
            f,args=callee(x); d=callee_declaration(f)
            need(d['name']=='operator=' and len(args)==2 and typ(args[0])==typ(args[1])=='uint4' and qual_type(d) in {'uint4 &(uint4 &&) noexcept','uint4 &(const uint4 &) noexcept'},'integer packed assignment declaration')
            vals={l:self.val(args[1],l) for l in active}
            for l,v in vals.items(): self.assign(args[0],l,v)
            return
        if k=='CallExpr':
            try: f,args=callee(x); d=callee_declaration(f); name=d['name']
            except Exception: name=''
            if name in {'__syncthreads','__threadfence'}:
                need(qual_type(d)=='void ()' and not args,'integer synchronization signature')
                if name=='__syncthreads':
                    need(active==list(range(self.c['block'][0])),'integer barrier requires a complete block')
                    self.ready=dict(self.memory); self.writers={}; self.readers={}
                return
            for l in active: self.val(x,l)
            return
        need(False,'unsupported integer statement',node_kind=k)
