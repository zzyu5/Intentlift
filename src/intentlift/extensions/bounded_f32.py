"""Finite integer control, private storage, f32 DAGs and packed transport.
Assignments construct ordered DAGs; no reduction formula is recognized.
Integer vectors carry opaque float components, never integer arithmetic.
"""
import itertools
import math
import re
from intentlift.core.errors import LiftError, require
from ._dsl_emit import parallel_headers
from ._cuda_ast import children, walk, qual_type, callee, callee_declaration, source_spelling, INDEX_OPERATORS, INDEX_COMPARE
from . import simt_members

def need(ok,message,**details):
    require(ok,message,kind='capability_missing',**details)
def ty(x):
    return (qual_type(x) or '').replace('__restrict','').removeprefix('const ').strip()
def lanes(t):
    if t in {'float','int','unsigned int'}:return 1
    if t in {'float2','unsigned long long'}:return 2
    if t=='ulonglong4':return 8
    m=re.fullmatch(r'float\[(\d+)\]',t)
    return int(m[1]) if m else 0

def capture_f32(parsed,context,registry):
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function']
    ps=[p for p in children(fn) if p.get('kind')=='ParmVarDecl']
    outs=[i for i,a in enumerate(abi) if a['mode']=='output']
    if (not abi or len(ps)!=len(abi) or len(outs)!=1 or any(a['dtype']!='f32' or a['mode'] not in {'input','output'} for a in abi)):return None
    for p,a in zip(ps,abi):
        if (ty(p)!='float *' or p.get('name')!=a['name'] or a['mode']=='output' and (qual_type(p) or '').startswith('const ') or not 1<=len(a['shape'])<=4 or any(type(z) is not int or z<=0 for z in a['shape'])):return None
    body=next((x for x in children(fn) if x.get('kind')=='CompoundStmt'),None)
    if body is None or not any(x.get('kind') in {'ForStmt','WhileStmt'} for x in walk(body)):return None
    if any(x.get('storageClass') or x.get('kind') in {'CUDADeviceAttr','CUDASharedAttr'} for x in walk(body)):return None
    grid,block=c['grid'],c['block'];out=outs[0];shape=tuple(abi[out]['shape']);n=math.prod(shape)
    need(c['shared_mem']==0 and len(grid)==len(block)==3 and all(type(z) is int and 0<z<=1024 for z in grid+block) and math.prod(grid)*math.prod(block)<=65536 and n<=4096,'f32 finite launch proof bound')
    ids={p['id']:i for i,p in enumerate(ps)};writes={};nodes=[];intern={};budget=[0]
    def node(op,*args):
        key=(op,*args)
        if key not in intern:intern[key]=len(nodes);nodes.append(key)
        return ('v',intern[key])
    def isv(v):return isinstance(v,tuple) and len(v)==2 and v[0]=='v'
    def pack(vs):return ('pack',tuple(vs))
    def unpack(v):return v[1] if isinstance(v,tuple) and v[0]=='pack' else (v,)
    def ptr(space,key,offset,t):return ('ptr',space,key,offset,t)
    def isp(v):return isinstance(v,tuple) and v[0]=='ptr'
    def run(bc,tc):
        env={};memory={};counter=[0]
        launch={'blockIdx':bc,'threadIdx':tc,'blockDim':tuple(block),'gridDim':tuple(grid)}
        def allocate(t,vs):
            counter[0]+=1;key=('tmp',counter[0]);memory[key]=list(vs)
            return ptr('local',key,0,t)
        def integer(x):
            v=value(x);need(type(v) in {int,bool},'f32 schedule depends on floating data',node_kind=x.get('kind'))
            return v
        def checked(v,t):
            need(t in {'int','unsigned int','bool'} and (type(v) is bool if t=='bool' else 0<=v<1<<32 if t=='unsigned int' else -(1<<31)<=v<1<<31),'integer control overflow or unsupported type',dtype=t,actual=v)
            return v
        def location(x):
            k=x.get('kind');cs=children(x);t=ty(x)
            if k in {'ParenExpr','MaterializeTemporaryExpr'}:
                if k=='MaterializeTemporaryExpr':return allocate(t,unpack(value(cs[0])))
                return location(cs[0])
            if k=='DeclRefExpr':
                key=x.get('referencedDecl',{}).get('id');need(key in env,'unbound private declaration',declaration=key)
                return env[key]
            if k=='UnaryOperator' and x.get('opcode')=='*':
                p=value(cs[0]);need(isp(p) and p[4]==t,'dereference type mismatch',dtype=t);return p
            if k=='ArraySubscriptExpr':
                p=value(cs[0]);i=integer(cs[1]);need(isp(p),'subscript needs pointer')
                return ptr(p[1],p[2],p[3]+i*lanes(p[4]),t)
            if k=='MemberExpr':
                need(len(cs)==1,'member base arity');p=value(cs[0]) if x.get('isArrow') else location(cs[0]);need(isp(p),'member base must be storage')
                base=p[4];name=x.get('name')
                need((base=='float2' and name in {'x','y'} and t=='float') or (base=='ulonglong4' and name in {'x','y','z','w'} and t=='unsigned long long'),'unsupported packed member layout',base_type=base,dtype=t)
                return ptr(p[1],p[2],p[3]+'xyzw'.index(name)*(2 if base=='ulonglong4' else 1),t)
            need(False,'unsupported private/global lvalue',node_kind=k,dtype=t)
        def load(p):
            need(isp(p) and lanes(p[4])>0,'unsupported storage read');_,space,key,off,t=p;w=lanes(t)
            if space=='global':
                need(abi[key]['mode']=='input' and 0<=off and off+w<=math.prod(abi[key]['shape']),'global read effect or bounds',slot=key,address=off,lanes=w)
                vs=[node('read',key,off+i) for i in range(w)]
            else:
                need(key in memory and 0<=off and off+w<=len(memory[key]),'private read bounds',address=off,lanes=w);vs=memory[key][off:off+w]
                need(all(v is not None for v in vs),'uninitialized private component',address=off)
            return vs[0] if w==1 else pack(vs)
        def store(p,v):
            need(isp(p),'store requires location');_,space,key,off,t=p;w=lanes(t);vs=unpack(v)
            need(w>0 and len(vs)==w,'store component arity',dtype=t,actual=len(vs))
            if space=='local':
                need(key in memory and 0<=off and off+w<=len(memory[key]),'private write bounds',address=off);memory[key][off:off+w]=vs
            else:
                need(key==out and 0<=off and off+w<=n and all(isv(z) for z in vs),'global store effect/type/bounds',slot=key,address=off)
                for i,z in enumerate(vs):
                    need(off+i not in writes,'multiple global store owners',address=off+i,block=bc,thread=tc);writes[off+i]=z[1]
        def value(x):
            k=x.get('kind');cs=children(x);t=ty(x)
            if k in {'ParenExpr','ExprWithCleanups','MaterializeTemporaryExpr','CXXBindTemporaryExpr','ConstantExpr'}:
                need(len(cs)==1,'value wrapper arity',node_kind=k);return value(cs[0])
            if k in {'ImplicitCastExpr','CStyleCastExpr','CXXReinterpretCastExpr','CXXStaticCastExpr'}:
                need(len(cs)==1,'cast arity');ck=x.get('castKind');s=ty(cs[0])
                if ck=='ArrayToPointerDecay':
                    p=location(cs[0]);need(re.fullmatch(r'float\[\d+\]',s) and t=='float *','unsupported array decay');return ptr(p[1],p[2],p[3],'float')
                v=value(cs[0])
                if ck in {'NoOp','LValueToRValue'}:
                    need(t==s,'non-equivalent wrapper conversion',cast_kind=ck,source_type=s,result_type=t);return v
                if ck=='IntegralCast':
                    need(type(v) in {int,bool} and t in {'int','unsigned int'},'unsupported integral cast',source_type=s,result_type=t);return checked(int(v)%(1<<32) if t=='unsigned int' else int(v),t)
                if ck=='BitCast':
                    need(isp(v) and s.endswith(' *') and t.endswith(' *') and lanes(v[4])>0 and (lanes(t[:-2])>0 or t=='void *'),'unsupported transport pointer cast',source_type=s,result_type=t)
                    target=t[:-2];w=lanes(target);need(not w or v[3]%min(w,2)==0,'misaligned transport pointer');return ptr(v[1],v[2],v[3],target)
                need(False,'unsupported f32 conversion',cast_kind=ck,source_type=s,result_type=t)
            if k=='IntegerLiteral':return checked(int(x['value']),t)
            if k=='FloatingLiteral':
                need(t=='float' and math.isfinite(float(x['value'])),'unsupported floating literal',dtype=t);return node('literal',float(x['value']))
            if k=='DeclRefExpr':
                key=x.get('referencedDecl',{}).get('id')
                if key in ids:return ptr('global',ids[key],0,'float')
                return load(location(x))
            if k=='PseudoObjectExpr':
                refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind')=='DeclRefExpr'};names={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
                need(len(refs)==len(names)==1,'ambiguous launch builtin');name,dtype=next(iter(refs));axis=next(iter(names))
                need(name in launch and dtype=='const __cuda_builtin_'+name+'_t' and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'unbound launch builtin');return launch[name]['xyz'.index(axis[-1])]
            if k in {'ArraySubscriptExpr','MemberExpr'}:return load(location(x))
            if k=='UnaryOperator':
                op=x.get('opcode')
                if op=='&':return location(cs[0])
                if op=='*':return load(location(x))
            if k=='CXXConstructExpr':
                need(t in {'float2','ulonglong4'} and not cs and x.get('ctorType',{}).get('qualType')=='void () noexcept','unsupported packed constructor',dtype=t,signature=x.get('ctorType'));return pack([None]*lanes(t))
            if k=='BinaryOperator':
                op=x.get('opcode');need(len(cs)==2,'binary arity');a=value(cs[0]);b=value(cs[1])
                if isp(a):
                    need(op in {'+','-'} and type(b) is int and lanes(a[4])>0 and t.endswith(' *'),'unsupported pointer arithmetic');return ptr(a[1],a[2],a[3]+(b if op=='+' else -b)*lanes(a[4]),a[4])
                if type(a) in {int,bool} and type(b) in {int,bool}:
                    if op in INDEX_COMPARE:return INDEX_COMPARE[op](a,b)
                    need(op in INDEX_OPERATORS,'unsupported integer operation',opcode=op);need(op not in {'/','%'} or a>=0 and b>0,'undefined integer division');need(op not in {'<<','>>'} or a>=0 and 0<=b<32,'undefined integer shift');return checked(INDEX_OPERATORS[op](a,b),t)
                need(t=='float' and all(ty(z)=='float' for z in cs) and isv(a) and isv(b) and op in {'+','-','*','/'},'unsupported f32 arithmetic',opcode=op,operand_types=[ty(z) for z in cs]);return node('binary',op,a[1],b[1])
            if k=='CallExpr':
                f,args=callee(x);d=callee_declaration(f);name=d['name'];sig=qual_type(d)
                if name=='rsqrtf':
                    need(sig=='float (float)' and t=='float' and len(args)==1 and ty(args[0])=='float','unsupported math signature',signature=sig);a=value(args[0]);need(isv(a),'math argument must be f32');return node('math','rsqrt',a[1])
                if name in {'make_float2','make_ulonglong4'}:
                    expected='float2 (float, float)' if name=='make_float2' else 'ulonglong4 (unsigned long long, unsigned long long, unsigned long long, unsigned long long)';at='float' if name=='make_float2' else 'unsigned long long';count=2 if name=='make_float2' else 4
                    need(sig==expected and t==('float2' if count==2 else 'ulonglong4') and len(args)==count and all(ty(a)==at for a in args),'unsupported vector construction signature',signature=sig)
                    vs=tuple(z for a in args for z in unpack(value(a)));need(len(vs)==lanes(t) and all(isv(z) for z in vs),'nontransport integer vector construction');return pack(vs)
                if name=='load_global_256':
                    need(sig=='ulonglong4 (const ulonglong4 *)' and t=='ulonglong4' and len(args)==1 and ty(args[0])=='ulonglong4 *' and source_spelling(f)==b'tl::load_global_256','unsupported packed load signature',signature=sig,argument_types=[ty(a) for a in args])
                    p=value(args[0]);need(isp(p) and p[1]=='global' and p[4]=='ulonglong4' and p[3]%8==0,'unaligned global packed load');return load(p)
                need(False,'unsupported call in f32 independent member',callee=name,signature=sig)
            need(False,'unsupported finite f32 expression',node_kind=k,dtype=t)
        def statement(x):
            budget[0]+=1;need(budget[0]<=2000000,'finite f32 proof instruction budget');k=x.get('kind');cs=children(x)
            if k=='CompoundStmt':
                for z in cs:statement(z)
                return
            if k=='AttributedStmt':
                stmts=[z for z in cs if not (z.get('kind') or '').endswith('Attr')];need(len(stmts)==1,'unsupported statement attribute');statement(stmts[0]);return
            if k=='DeclStmt':
                for d in cs:
                    t=ty(d);w=lanes(t);need(d.get('kind')=='VarDecl' and not d.get('storageClass') and 0<w<=4096 and len(children(d))<=1,'unsupported automatic storage',dtype=t)
                    env[d['id']]=ptr('local',d['id'],0,t);memory[d['id']]=[None]*w
                    if children(d):store(env[d['id']],value(children(d)[0]))
                return
            if k=='BinaryOperator' and x.get('opcode')=='=':store(location(cs[0]),value(cs[1]));return
            if k=='UnaryOperator' and x.get('opcode') in {'++','--'}:
                need(len(cs)==1 and ty(cs[0]) in {'int','unsigned int'},'unsupported loop update');store(location(cs[0]),checked(integer(cs[0])+(1 if x['opcode']=='++' else -1),ty(cs[0])));return
            if k=='ForStmt':
                need(len(cs)==5 and not cs[1].get('kind'),'unsupported for control layout');statement(cs[0]);count=0
                while integer(cs[2]):
                    count+=1;need(count<=4096,'finite for iteration bound');statement(cs[4]);statement(cs[3])
                return
            if k=='WhileStmt':
                need(len(cs)==2,'while layout');count=0
                while integer(cs[0]):
                    count+=1;need(count<=4096,'finite while iteration bound');statement(cs[1])
                return
            if k=='IfStmt':
                need(len(cs) in {2,3},'if control layout');cond=integer(cs[0])
                if cond:statement(cs[1])
                elif len(cs)==3:statement(cs[2])
                return
            if k=='CallExpr':
                f,args=callee(x);d=callee_declaration(f)
                need(d['name']=='store_global_256' and qual_type(d)=='void (void *, const ulonglong4 &)' and source_spelling(f)==b'tl::store_global_256' and len(args)==2 and ty(args[0])=='void *' and ty(args[1])=='ulonglong4','unsupported global effect',signature=qual_type(d))
                p=value(args[0]);v=value(args[1]);need(isp(p) and p[1]=='global' and p[4]=='void' and p[3]%8==0,'unaligned packed store');store(ptr(p[1],p[2],p[3],'ulonglong4'),v);return
            need(False,'unsupported finite f32 statement',node_kind=k)
        statement(body)
    for bc in itertools.product(*(range(z) for z in grid)):
        for tc in itertools.product(*(range(z) for z in block)):run(bc,tc)
    need(sorted(writes)==list(range(n)),'global writes must cover every output once',expected=n,actual=len(writes))
    # Zip expressions over all owners. Every read leaf's affine mapping is
    # checked at every output, including reads used in private loop updates.
    merged=[];cache={}
    def merge(vs):
        vs=tuple(vs)
        if vs in cache:return cache[vs]
        ns=[nodes[v] for v in vs];op=ns[0][0];need(all(z[0]==op for z in ns),'nonuniform member value topology')
        if op=='read':
            slot=ns[0][1];need(all(z[1]==slot for z in ns),'nonuniform input binding');addrs=[z[2] for z in ns];origin=addrs[0];strides=[]
            for j,dim in enumerate(shape):strides.append(addrs[math.prod(shape[j+1:])]-origin if dim>1 else 0)
            for pos,addr in enumerate(addrs):
                rem=pos;coords=[]
                for dim in reversed(shape):coords.append(rem%dim);rem//=dim
                need(origin+sum(a*b for a,b in zip(coords[::-1],strides))==addr,'read mapping not affine on complete domain',address=addr,output=pos)
            result=('read',slot,origin,tuple(strides))
        elif op=='literal':
            need(all(z==ns[0] for z in ns),'nonuniform literal');result=ns[0]
        elif op=='binary':
            need(all(z[1]==ns[0][1] for z in ns),'nonuniform binary operation');result=(op,ns[0][1],merge([z[2] for z in ns]),merge([z[3] for z in ns]))
        else:
            need(op=='math' and all(z[1]==ns[0][1] for z in ns),'nonuniform math operation');result=(op,ns[0][1],merge([z[2] for z in ns]))
        index=len(merged);merged.append(result);cache[vs]=index;return index
    root=merge([writes[i] for i in range(n)])
    return {'parameters':abi,'shape':shape,'store':out,'expression':{'op':'finite_f32','nodes':merged,'root':root}}

def capture(parsed,context,registry):
    try:
        result = capture_f32(parsed, context, registry)
    except LiftError as error:
        if error.kind != 'capability_missing':
            raise
        try:
            return simt_members.capture(parsed, context, registry)
        except LiftError as fallback_error:
            if fallback_error.kind != 'capability_missing':
                raise
            raise error from fallback_error
    return result if result is not None else simt_members.capture(parsed,context,registry)

def emit(program,context,registry):
    e=program['expression']
    if e['op']!='finite_f32':return simt_members.emit(program,context,registry)
    abi=program['parameters'];shape=program['shape'];out=f"arg{program['store']}";coords=tuple(f'i{j}' for j in range(len(shape)))
    params=', '.join(f"arg{i}: I.{('In' if a['mode']=='input' else 'Out')}[I.f32, {tuple(a['shape'])}]" for i,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({params}):',*parallel_headers(out,coords)];indent='    '*(len(coords)+1)
    for i,v in enumerate(e['nodes']):
        if v[0]=='read':
            _,s,origin,strides=v;dims=abi[s]['shape'];flat=' + '.join([str(origin)]+[f'{stride} * {coord}' for stride,coord in zip(strides,coords) if stride]);subs=[f'(({flat}) // {math.prod(dims[j+1:])}) % {dim}' for j,dim in enumerate(dims)];text=f"arg{s}[{', '.join(subs)}]"
        elif v[0]=='literal':text=f'I.f32({v[1]!r})'
        elif v[0]=='binary':text=f'(v{v[2]} {v[1]} v{v[3]})'
        else:text=f'I.{v[1]}(v{v[2]})'
        lines.append(indent+f'v{i} = {text}')
    lines.append(indent+f"{out}[{', '.join(coords)}] = v{e['root']}")
    return '\n'.join(lines)+'\n'

def register(registry):
    registry.stage('cuda.finite_f32_or_members','cuda_ast','pointwise',capture)
    registry.stage('intentdsl.finite_f32_or_emit','pointwise','intentdsl_source',emit)
