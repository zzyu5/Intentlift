"""Bounded SIMT evaluation composed with checked row-member emission."""
import math
import re
import struct
from . import tile_members as fallback
from ._cuda_ast import children as ch, walk, qual_type as qt, callee, callee_declaration, source_spelling
from intentlift.core.errors import require
from ._dsl_emit import parallel_headers, select_ranges

class Unmatched(Exception):
    pass

def check(ok, message):
    if not ok: raise Unmatched(message)

def canonical_type(n):
    return n.get('type',{}).get('desugaredQualType',qt(n)) or ''

class Machine:
    def __init__(self, parsed):
        self.ps=parsed['contract']['parameters'];self.ct=parsed['contract']
        self.fn=parsed['function'];self.nodes=[];self.cache={};self.writes={};self.env={};self.alive=set();self.active=set()
        self.params=[n for n in ch(self.fn) if n.get('kind')=='ParmVarDecl']
        check(len(self.params)==len(self.ps),'parameter count')
        for p,a in zip(self.params,self.ps):
            t=qt(p).replace('__restrict','').strip()
            check(t in {'float *','const float *'} and a['dtype']=='f32' and a['mode'] in {'input','output'},'FP32 independent pointer effects')
            check(not t.startswith('const') or a['mode']=='input','const effect')
            check(len(a['shape']) in {1,2} and all(type(d)==int and d>0 for d in a['shape']),'static shape')
        check(self.ct['block'][1:]==[1,1] and self.ct['grid'][1:]==[1,1] and self.ct['shared_mem']==0,'one dimensional independent tiles')
        self.width=self.ct['block'][0];self.count=self.width*self.ct['grid'][0]
        check(0<self.count<=4096,'bounded launch')
        for t in range(self.count):
            self.env[t]={p['id']:('p',i,0) for i,p in enumerate(self.params)}
        self.alive=set(self.env)
    def node(self,*v):
        if v not in self.cache:
            self.cache[v]=len(self.nodes);self.nodes.append(v)
        return ('v',self.cache[v])
    def constant(self,v):
        return self.node('literal',struct.unpack('f',struct.pack('f',float(v)))[0])
    def isv(self,v):return isinstance(v,tuple) and v[0]=='v'
    def ptr(self,v):return isinstance(v,tuple) and v[0]=='p'
    def integer(self,v,ty):
        check(type(v) in {int,bool},'integer schedule must be concrete')
        if ty=='unsigned int':return int(v)%(1<<32)
        check(-(1<<31)<=v<(1<<31),'signed integer overflow')
        return int(v)
    def binary(self,op,a,b,ty):
        if self.ptr(a) or self.ptr(b):
            if op in {'==','!='}:
                check((self.ptr(a) and b is None) or (a is None and self.ptr(b)),'pointer comparison')
                return op=='!='
            check(op=='+' and self.ptr(a) and type(b)==int,'pointer addition')
            return ('p',a[1],a[2]+b)
        if self.isv(a) or self.isv(b):
            check(self.isv(a) and self.isv(b) and op in {'+','-','*','/'} and ty=='float','typed FP32 binary')
            return self.node(op,a[1],b[1])
        check(type(a) in {int,bool} and type(b) in {int,bool},'concrete schedule binary')
        if op in {'<','<=','>','>=','==','!='}:
            return {'<':a<b,'<=':a<=b,'>':a>b,'>=':a>=b,'==':a==b,'!=':a!=b}[op]
        if op in {'&&','||'}:return bool(a and b) if op=='&&' else bool(a or b)
        check(op in {'+','-','*','/','%'} and (op not in {'/','%'} or a>=0 and b>0),'integer arithmetic')
        v={'+':lambda:a+b,'-':lambda:a-b,'*':lambda:a*b,'/':lambda:a//b,'%':lambda:a%b}[op]()
        return self.integer(v,ty)
    def load(self,p):
        check(self.ptr(p),'read pointer')
        _,s,i=p; a=self.ps[s]
        check(a['mode']=='input' and 0<=i<math.prod(a['shape']),'read effect and bounds')
        return self.node('read',s,i)
    def store(self,p,v,t):
        check(self.ptr(p) and self.isv(v),'typed store')
        _,s,i=p;a=self.ps[s]
        check(a['mode']=='output' and 0<=i<math.prod(a['shape']),'write effect and bounds')
        check((s,i) not in self.writes,'unique store ownership')
        self.writes[s,i]=v[1]
    def member(self,m,t):
        check(m.get('kind')=='MemberExpr' and len(ch(m))==1,'member receiver')
        return self.expr(ch(m)[0],t)
    def expr(self,n,t):
        k=n.get('kind'); cs=ch(n);ty=qt(n)
        if k in {'ExprWithCleanups','MaterializeTemporaryExpr','ParenExpr'}:
            check(len(cs)==1,'single wrapper');return self.expr(cs[0],t)
        if k=='ImplicitCastExpr':
            check(len(cs)==1,'cast arity');cast=n.get('castKind')
            v=self.expr(cs[0],t)
            if cast in {'NoOp','LValueToRValue'}:return v
            if cast=='IntegralCast':return self.integer(v,ty)
            if cast=='IntegralToFloating':
                check(ty=='float' and type(v)==int,'integer to float');return self.constant(v)
            if cast=='FloatingCast':
                check(ty=='float' and cs[0].get('kind')=='FloatingLiteral','literal narrowing only');return self.constant(float(cs[0]['value']))
            if cast=='UncheckedDerivedToBase':
                check(isinstance(v,tuple) and v[0]=='g' and 'thread_block_tile<32' in canonical_type(n),'tile base conversion');return v
            if cast=='UserDefinedConversion':
                check(isinstance(v,tuple) and v[0]=='g' and 'thread_block_tile<32' in canonical_type(n),'tile conversion');return v
            if cast=='NullToPointer':check(v is None,'null conversion');return v
            raise Unmatched('unsupported cast '+str(cast))
        if k=='FloatingLiteral':
            check(ty=='float','floating literal type');return self.constant(float(n['value']))
        if k=='IntegerLiteral':return int(n['value'])
        if k=='CXXNullPtrLiteralExpr':return None
        if k=='DeclRefExpr':
            key=n.get('referencedDecl',{}).get('id');check(key in self.env[t],'bound local value');return self.env[t][key]
        if k=='PseudoObjectExpr':
            refs=[x for x in walk(n) if x.get('kind')=='DeclRefExpr'];ms=[x for x in walk(n) if x.get('kind')=='MemberExpr']
            check(refs and ms and all(x.get('name')=='__fetch_builtin_x' for x in ms),'CUDA x coordinate')
            names={x.get('referencedDecl',{}).get('name') for x in refs}
            check(names in ({'blockIdx'},{'threadIdx'}),'CUDA builtin binding')
            check(all(canonical_type(x) in {'const __cuda_builtin_blockIdx_t','const __cuda_builtin_threadIdx_t'} for x in refs),'CUDA builtin type')
            return t//self.width if names=={'blockIdx'} else t%self.width
        if k=='BinaryOperator':
            check(len(cs)==2 and n.get('opcode')!='=','binary expression')
            return self.binary(n['opcode'],self.expr(cs[0],t),self.expr(cs[1],t),ty)
        if k=='ArraySubscriptExpr':
            a,b=(self.expr(x,t) for x in cs);return self.load(self.binary('+',a,b,'float *'))
        if k in {'CallExpr','CXXMemberCallExpr'}:
            f=cs[0]
            if f.get('kind')=='ImplicitCastExpr' and f.get('castKind')=='FunctionToPointerDecay':f=ch(f)[0]
            if f.get('kind')=='MemberExpr':
                g=self.member(f,t);name=f.get('name')
                check(len(cs)==1 and isinstance(g,tuple) and g[0]=='g','tile method signature')
                if name=='operator thread_block_tile':
                    check('thread_block_tile<32' in canonical_type(n),'same width tile conversion');return g
                check(g[1]==32,'single warp tile method')
                return {'thread_rank':t%self.width%32,'size':32,'meta_group_size':self.width//32,'meta_group_rank':t%self.width//32}[name]
            ref,args=callee(n);decl=callee_declaration(ref);name=decl['name'];sig=qt(decl)
            if name=='this_thread_block':
                check(len(args)==0 and sig=='thread_block ()' and source_spelling(ref).split(b'::')[-1]==b'this_thread_block','thread block signature')
                return ('g',self.width,t//self.width*self.width,decl['id'])
            if name=='tiled_partition':
                check(len(args)==1 and re.fullmatch(rb'(?:[A-Za-z_]\w*::)*tiled_partition<32>',source_spelling(ref)) is not None and 'const cooperative_groups::__v1::thread_block &' in sig,'tile partition signature')
                g=self.expr(args[0],t)
                check(g[0]=='g' and g[1]==self.width and self.width%32==0 and 'thread_block_tile<32' in canonical_type(n),'complete tile partition')
                return ('g',32,t//32*32,decl['id'])
            if name=='reduce':
                check(len(args)==3 and 'const cooperative_groups::__v1::thread_block_tile<32> &' in sig and ', float &' in sig and 'cooperative_groups::__v1::plus<float> &&' in sig,'FP32 plus reduction signature')
                check(re.fullmatch(rb'(?:[A-Za-z_]\w*::)*reduce',source_spelling(ref)) is not None and canonical_type(args[2])=='cooperative_groups::__v1::plus<float>','plus functor binding')
                check(all(x.get('kind') in {'MaterializeTemporaryExpr','CXXFunctionalCastExpr','InitListExpr'} for x in walk(args[2])),'empty plus functor')
                g=self.expr(args[0],t);check(g[0]=='g' and g[1]==32,'reduction group')
                tids=list(range(g[2],g[2]+32));check(set(tids)<=self.active,'full participating tile')
                check(all(self.expr(args[0],u)==g for u in tids),'same tile receiver binding')
                vals=[self.expr(args[1],u) for u in tids];check(all(self.isv(v) for v in vals),'FP32 reduction values')
                for off in (16,8,4,2,1):vals=[self.node('+',v[1],vals[i^off][1]) for i,v in enumerate(vals)]
                return vals[t-g[2]]
            if name=='__ldcs':
                check(sig=='float (const float *)' and len(args)==1 and qt(args[0])=='const float *','streaming load signature')
                return self.load(self.expr(args[0],t))
            if name=='rsqrtf':
                check(sig=='float (float)' and len(args)==1 and qt(args[0])=='float','rsqrt signature')
                v=self.expr(args[0],t);check(self.isv(v),'rsqrt value');return self.node('rsqrt',v[1])
            raise Unmatched('unsupported call '+name)
        raise Unmatched('unsupported expression '+str(k))
    def statement(self,n,tids):
        tids=[t for t in tids if t in self.alive]
        if not tids:return
        self.active=set(tids);k=n.get('kind');cs=ch(n)
        if k=='CompoundStmt':
            for x in cs:self.statement(x,tids)
            return
        if k=='DeclStmt':
            for d in cs:
                if d.get('kind')=='NamespaceAliasDecl':continue
                check(d.get('kind')=='VarDecl' and not d.get('storageClass') and len(ch(d))==1,'automatic initialized declaration')
                vals=[self.expr(ch(d)[0],t) for t in tids]
                for t,v in zip(tids,vals):self.env[t][d['id']]=v
            return
        if k=='ExprWithCleanups':check(len(cs)==1,'statement wrapper');return self.statement(cs[0],tids)
        if k=='IfStmt':
            check(len(cs) in {2,3},'if structure')
            vals=[self.expr(cs[0],t) for t in tids];check(all(type(v) in {int,bool} for v in vals),'concrete branch')
            self.statement(cs[1],[t for t,v in zip(tids,vals) if v])
            if len(cs)==3:self.statement(cs[2],[t for t,v in zip(tids,vals) if not v])
            return
        if k=='ReturnStmt':check(not cs,'void return');self.alive.difference_update(tids);return
        if k=='ForStmt':
            check(len(cs)==5 and cs[1]=={},'for structure');self.statement(cs[0],tids)
            for iteration in range(4096):
                running=[]
                for t in tids:
                    if t not in self.alive:continue
                    v=self.expr(cs[2],t);check(type(v) in {int,bool},'concrete loop bound')
                    if v:running.append(t)
                if not running:return
                self.statement(cs[4],running);self.statement(cs[3],running)
            raise Unmatched('bounded loop exceeded')
        if k in {'BinaryOperator','CompoundAssignOperator'}:
            check(len(cs)==2 and (k=='CompoundAssignOperator' or n.get('opcode')=='='),'assignment statement')
            lhs,rhs=cs;check(lhs.get('kind')=='DeclRefExpr','local assignment')
            key=lhs['referencedDecl']['id'];check(all(key in self.env[t] for t in tids),'defined local')
            vals=[self.expr(rhs,t) for t in tids]
            if k=='CompoundAssignOperator':vals=[self.binary(n['opcode'][:-1],self.env[t][key],v,qt(n)) for t,v in zip(tids,vals)]
            for t,v in zip(tids,vals):self.env[t][key]=v
            return
        if k=='CallExpr':
            ref,args=callee(n);decl=callee_declaration(ref)
            check(decl['name']=='__stcs' and qt(decl)=='void (float *, float)' and len(args)==2 and [qt(a) for a in args]==['float *','float'],'streaming store signature')
            for t in tids:self.store(self.expr(args[0],t),self.expr(args[1],t),t)
            return
        raise Unmatched('unsupported statement '+str(k))
    def capture(self):
        body=next(n for n in ch(self.fn) if n.get('kind')=='CompoundStmt')
        self.statement(body,list(self.env))
        outs=[i for i,p in enumerate(self.ps) if p['mode']=='output']
        check(outs,'observable output')
        rows=self.ps[outs[0]]['shape'][0]
        check(all(self.ps[s]['shape'][0]==rows for s in outs),'shared leading member domain')
        expected={(s,i) for s in outs for i in range(math.prod(self.ps[s]['shape']))}
        check(set(self.writes)==expected,'exact complete launch write coverage')
        # Normalize each read separately for EVERY row, including all participating
        # blocks. Equality of the resulting DAGs proves coordinate substitution.
        normalized=[];intern={};memo={}
        def norm(v,row):
            if (v,row) in memo:return memo[v,row]
            x=self.nodes[v];op=x[0]
            if op=='read':
                _,s,i=x;shape=self.ps[s]['shape'];coords=[]
                for axis,d in enumerate(shape):
                    stride=math.prod(shape[axis+1:]);coords.append(i//stride%d)
                if shape[0]==rows and coords[0]==row:coords[0]='row'
                y=('read',s,tuple(coords))
            elif op=='literal':y=x
            else:y=(op,*(norm(z,row) for z in x[1:]))
            if y not in intern:intern[y]=len(normalized);normalized.append(y)
            memo[v,row]=intern[y];return intern[y]
        roots={}
        for s in outs:
            cols=math.prod(self.ps[s]['shape'][1:])
            first=[norm(self.writes[s,c],0) for c in range(cols)]
            for row in range(rows):
                check([norm(self.writes[s,row*cols+c],row) for c in range(cols)]==first,'full-domain read/value mapping differs by row')
            roots[s]=first
        return {'parameters':self.ps,'shape':self.ps[outs[0]]['shape'],'store':outs[0],
                'expression':{'op':'cooperative_members','nodes':normalized,'roots':roots}}

def capture(parsed,context,registry):
    # Applicability precedes schedule interpretation and ABI-dependent access.
    ps=parsed['contract']['parameters'];fn=parsed['function']
    relevant=any(n.get('kind')=='CallExpr' and any(x.get('referencedDecl',{}).get('name')=='reduce' for x in ch(ch(n)[0])) for n in walk(fn) if ch(n))
    if relevant and ps and all(p['dtype']=='f32' and p['mode'] in {'input','output'} for p in ps):
        try:return Machine(parsed).capture()
        except Unmatched as e:
            require(False,'cooperative member proof failed',kind='capability_missing',diagnostic_code='cooperative_member_proof',check=str(e))
    return fallback.capture(parsed,context,registry)

def emit(program,context,registry):
    e=program['expression']
    if e['op']!='cooperative_members':return fallback.emit(program,context,registry)
    ps=program['parameters'];roots=e['roots'];nodes=e['nodes']
    args=', '.join(f"arg{i}: I.{('In' if p['mode']=='input' else 'Out')}[I.f32, {tuple(p['shape'])}]" for i,p in enumerate(ps))
    lead=next(iter(roots));lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers(f'arg{lead}',('row',))]
    emitted=set()
    def value(v):
        if v in emitted:return f'v{v}'
        x=nodes[v];op=x[0]
        if op=='read':s=f"arg{x[1]}[{', '.join(str(c) for c in x[2])}]"
        elif op=='literal':s=f'I.f32({x[1]!r})'
        elif op=='rsqrt':s=f'I.rsqrt({value(x[1])})'
        else:s=f'({value(x[1])} {op} {value(x[2])})'
        lines.append(f'        v{v} = {s}');emitted.add(v);return f'v{v}'
    # Row DAG is shared by all rank-one and rank-two output members.
    values={s:[value(v) for v in vs] for s,vs in roots.items()}
    for s,vs in values.items():
        if len(ps[s]['shape'])==1:lines.append(f'        arg{s}[row] = {vs[0]}')
    for s,vs in values.items():
        if len(ps[s]['shape'])==2:
            lines.append(f'        for col in I.parallel(arg{s}.dim(1)):')
            text = select_ranges('col', ((col + 1, value) for col, value in enumerate(vs)))
            lines.append(f'            arg{s}[row, col] = {text}')
    return '\n'.join(lines)+'\n'

def register(registry):
    registry.stage('cuda.cooperative_members','cuda_ast','pointwise',capture)
    registry.stage('intentdsl.cooperative_members','pointwise','intentdsl_source',emit)
