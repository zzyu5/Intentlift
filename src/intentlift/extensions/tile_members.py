"""Bounded SIMT capture for pure f32 cooperative tile member programs.

Control and addresses are evaluated over every physical thread; floating values
form an ordered DAG. Row abstraction is accepted only after comparing every
output member's normalized DAG over the entire launch.
"""
import re
import math
import operator
from ._cuda_ast import children, walk, qual_type, callee, callee_declaration, source_spelling, index_values
from . import serial_rows
from ._dsl_emit import parallel_headers, select_ranges

class Unmatched(Exception):
    pass

def check(c):
    if not c: raise Unmatched()

def typ(n):
    return n.get('type',{}).get('desugaredQualType',qual_type(n)) or ''

def tile_width(n):
    t=typ(n)
    m=re.fullmatch(r'(?:const )?cooperative_groups::__v1::thread_block_tile<(\d+)(?:,.*)?>',t)
    return int(m[1]) if m else None

class Machine:
    def __init__(self,parsed):
        self.ps=parsed['contract']['parameters']; self.fn=parsed['function']
        self.block=parsed['contract']['block'];self.grid=parsed['contract']['grid']
        check(len(self.block)==3 and len(self.grid)==3 and self.block[1:]==[1,1] and self.grid[1:]==[1,1])
        self.nt=self.block[0];check(0<self.nt<=1024 and 0<self.grid[0]<=128)
        self.nodes=[];self.intern={};self.writes={};self.env=[];self.bx=0
    def node(self,*key):
        if key not in self.intern:
            check(len(self.nodes)<100000)
            self.intern[key]=len(self.nodes);self.nodes.append(key)
        return ('v',self.intern[key])
    def fp(self,v):return self.node('literal',float(v))
    def fpbin(self,op,a,b):
        check(isinstance(a,tuple) and a[0]=='v' and isinstance(b,tuple) and b[0]=='v')
        return self.node('binary',op,a[1],b[1])
    def integer(self,v,t):
        check(isinstance(v,(int,bool)))
        if t=='unsigned int':return int(v)%(1<<32)
        if t in ('int','const int'):check(-(1<<31)<=v<(1<<31))
        else:check(t=='bool')
        return int(v) if t!='bool' else bool(v)
    def binary(self,op,a,b,t):
        if t=='float':return self.fpbin(op,a,b)
        if isinstance(a,tuple) and a[0]=='p' and op in ('+','-'):
            check(isinstance(b,int));return ('p',a[1],a[2]+(b if op=='+' else -b))
        if op in ('==','!=') and (a is None or b is None):
            eq=a is None and b is None
            return eq if op=='==' else not eq
        check(isinstance(a,(int,bool)) and isinstance(b,(int,bool)))
        ops={'+':operator.add,'-':operator.sub,'*':operator.mul,'<':operator.lt,'>':operator.gt,'<=':operator.le,'>=':operator.ge,'==':operator.eq,'!=':operator.ne,'&&':lambda x,y:bool(x and y),'||':lambda x,y:bool(x or y)}
        check(op in ops)
        return self.integer(ops[op](a,b),t)
    def read(self,p):
        check(isinstance(p,tuple) and p[0]=='p')
        s,i=p[1:];a=self.ps[s]
        check(a['mode']=='input' and 0<=i<math.prod(a['shape']))
        return self.node('read',s,i)
    def call_parts(self,n):
        # Clang uses both direct MemberExpr decay and CXXMemberCallExpr.
        f=children(n)[0];args=children(n)[1:]
        while f.get('kind') in ('ImplicitCastExpr','ParenExpr'):
            check(len(children(f))==1);f=children(f)[0]
        if f.get('kind')=='MemberExpr':
            check(len(children(f))==1)
            return f.get('name'),args,children(f)[0],None
        ref,args=callee(n);d=callee_declaration(ref)
        return d['name'],args,None,(ref,d)
    def expr(self,n,mask):
        k=n.get('kind');cs=children(n);t=typ(n)
        if not mask:return {}
        if k in ('ExprWithCleanups','ParenExpr','MaterializeTemporaryExpr'):
            check(len(cs)==1);return self.expr(cs[0],mask)
        if k=='ImplicitCastExpr':
            check(len(cs)==1);c=n.get('castKind')
            if c in ('NoOp','LValueToRValue'):
                return self.expr(cs[0],mask)
            if c=='UncheckedDerivedToBase':
                v=self.expr(cs[0],mask);check(all(isinstance(x,tuple) and x[0]=='g' for x in v.values()));return v
            if c=='UserDefinedConversion':
                check(tile_width(n)==32);return self.expr(cs[0],mask)
            if c=='NullToPointer':check(cs[0].get('kind')=='CXXNullPtrLiteralExpr');return {l:None for l in mask}
            if c=='IntegralCast':return {l:self.integer(v,t) for l,v in self.expr(cs[0],mask).items()}
            if c=='IntegralToFloating':
                check(t=='float');return {l:self.fp(v) for l,v in self.expr(cs[0],mask).items()}
            raise Unmatched()
        if k=='IntegerLiteral':return {l:self.integer(int(n['value']),t) for l in mask}
        if k=='FloatingLiteral':check(t=='float');return {l:self.fp(float(n['value'])) for l in mask}
        if k=='DeclRefExpr':
            key=n.get('referencedDecl',{}).get('id');check(all(key in self.env[l] for l in mask));return {l:self.env[l][key] for l in mask}
        if k=='PseudoObjectExpr':
            v=index_values(n,self.nt,block=(self.bx,0,0));return {l:v[l] for l in mask}
        if k=='BinaryOperator':
            check(len(cs)==2 and n.get('opcode')!='=')
            a=self.expr(cs[0],mask);b=self.expr(cs[1],mask)
            return {l:self.binary(n['opcode'],a[l],b[l],t) for l in mask}
        if k=='ArraySubscriptExpr':
            check(len(cs)==2 and t in ('float','const float'))
            a=self.expr(cs[0],mask);b=self.expr(cs[1],mask)
            return {l:self.read(self.binary('+',a[l],b[l],'const float *')) for l in mask}
        if k in ('CallExpr','CXXMemberCallExpr'):
            name,args,recv,direct=self.call_parts(n)
            if recv is not None:
                vs=self.expr(recv,mask);check(not args)
                if name=='operator thread_block_tile':
                    check(tile_width(n)==32 and all(v==('g',32) for v in vs.values()));return vs
                check(name in ('thread_rank','size','meta_group_rank','meta_group_size'))
                check(all(v==('g',32) for v in vs.values()))
                check(t in ('unsigned int','int'))
                return {l:{'thread_rank':l%32,'size':32,'meta_group_rank':l//32,'meta_group_size':self.nt//32}[name] for l in mask}
            ref,d=direct;sig=qual_type(d)
            if name=='this_thread_block':
                check(t=='cooperative_groups::__v1::thread_block' and sig=='thread_block ()' and not args)
                return {l:('block',) for l in mask}
            if name=='tiled_partition':
                check(tile_width(n)==32 and len(args)==1 and self.nt%32==0)
                check(re.search(rb'(?:^|::)tiled_partition<32>',source_spelling(ref)) is not None)
                vs=self.expr(args[0],mask);check(all(v==('block',) for v in vs.values()))
                return {l:('g',32) for l in mask}
            if name=='reduce':
                check(len(args)==3 and t=='float' and 'cooperative_groups::__v1::thread_block_tile<32>' in sig and 'cooperative_groups::__v1::plus<float>' in sig)
                check(typ(args[2])=='cooperative_groups::__v1::plus<float>')
                check(all(x.get('kind') in ('MaterializeTemporaryExpr','CXXFunctionalCastExpr','InitListExpr') for x in walk(args[2])))
                group=self.expr(args[0],mask);check(all(v==('g',32) for v in group.values()))
                check(all(all(j in mask for j in range(l//32*32,l//32*32+32)) for l in mask))
                vs=self.expr(args[1],mask)
                check(all(isinstance(v,tuple) and v[0]=='v' for v in vs.values()))
                for offset in (16,8,4,2,1):vs={l:self.fpbin('+',v,vs[l^offset]) for l,v in vs.items()}
                return vs
            if name=='__ldcs':
                check(sig=='float (const float *)' and len(args)==1 and t=='float')
                return {l:self.read(v) for l,v in self.expr(args[0],mask).items()}
            if name=='rsqrtf':
                check(sig=='float (float)' and len(args)==1 and t=='float')
                vs=self.expr(args[0],mask);check(all(v[0]=='v' for v in vs.values()))
                return {l:self.node('math','rsqrt',v[1]) for l,v in vs.items()}
            raise Unmatched()
        raise Unmatched()
    def store(self,p,v):
        check(isinstance(p,tuple) and p[0]=='p' and isinstance(v,tuple) and v[0]=='v')
        s,i=p[1:];check(self.ps[s]['mode']=='output' and 0<=i<math.prod(self.ps[s]['shape']))
        check((s,i) not in self.writes);self.writes[s,i]=v[1]
    def statement(self,n,mask):
        if not mask:return set()
        k=n.get('kind');cs=children(n)
        if k in ('ExprWithCleanups','ParenExpr'):check(len(cs)==1);return self.statement(cs[0],mask)
        if k=='CompoundStmt':
            live=set(mask)
            for x in cs:live=self.statement(x,live)
            return live
        if k=='DeclStmt':
            for d in cs:
                if d.get('kind')=='NamespaceAliasDecl':continue
                check(d.get('kind')=='VarDecl' and len(children(d))==1 and not d.get('storageClass'))
                check(typ(d) in ('int','unsigned int','float','const float *','float *','cooperative_groups::__v1::thread_block') or tile_width(d)==32)
                vs=self.expr(children(d)[0],mask)
                for l in mask:self.env[l][d['id']]=vs[l]
            return set(mask)
        if k=='ReturnStmt':check(not cs);return set()
        if k=='IfStmt':
            check(len(cs) in (2,3));vs=self.expr(cs[0],mask);check(all(isinstance(v,(bool,int)) for v in vs.values()))
            yes={l for l in mask if vs[l]};no=set(mask)-yes
            return self.statement(cs[1],yes) | (self.statement(cs[2],no) if len(cs)==3 else no)
        if k=='ForStmt':
            check(len(cs)==5 and cs[1]=={});live=self.statement(cs[0],mask);check(live==set(mask))
            rest=set();iterations=0
            while live:
                cond=self.expr(cs[2],live);check(all(isinstance(v,(bool,int)) for v in cond.values()))
                active={l for l in live if cond[l]};rest |= live-active
                if not active:break
                live=self.statement(cs[4],active);live=self.statement(cs[3],live)
                iterations+=1;check(iterations<=2048)
            return rest
        if k in ('BinaryOperator','CompoundAssignOperator') and n.get('opcode') in ('=','+=','-=','*='):
            check(len(cs)==2 and cs[0].get('kind')=='DeclRefExpr')
            key=cs[0]['referencedDecl']['id'];vs=self.expr(cs[1],mask)
            for l in mask:
                check(key in self.env[l]);v=vs[l]
                if n['opcode']!='=':v=self.binary(n['opcode'][0],self.env[l][key],v,typ(n))
                self.env[l][key]=v
            return set(mask)
        if k=='CallExpr':
            name,args,recv,direct=self.call_parts(n)
            check(name=='__stcs' and recv is None and qual_type(direct[1])=='void (float *, float)' and len(args)==2)
            ps=self.expr(args[0],mask);vs=self.expr(args[1],mask)
            for l in mask:self.store(ps[l],vs[l])
            return set(mask)
        raise Unmatched()
    def run(self):
        params=[x for x in children(self.fn) if x.get('kind')=='ParmVarDecl']
        check(len(params)==len(self.ps))
        for p,a in zip(params,self.ps):
            check('float *' in typ(p) and a.get('kind','pointer')=='pointer' and a['dtype']=='f32' and a['mode'] in ('input','output') and a['shape'])
            check(('const float *' in typ(p))==(a['mode']=='input'))
        body=next(x for x in children(self.fn) if x.get('kind')=='CompoundStmt')
        for bx in range(self.grid[0]):
            self.bx=bx;self.env=[{p['id']:('p',s,0) for s,p in enumerate(params)} for l in range(self.nt)]
            self.statement(body,set(range(self.nt)))
        outputs=[s for s,p in enumerate(self.ps) if p['mode']=='output'];check(outputs)
        rows=self.ps[outputs[0]]['shape'][0];check(0<rows<=128)
        check(all(len(self.ps[s]['shape']) in (1,2) and self.ps[s]['shape'][0]==rows for s in outputs))
        check(set(self.writes)=={(s,i) for s in outputs for i in range(math.prod(self.ps[s]['shape']))})
        # Normalize every concrete global read in every output DAG, not merely
        # stores or the first block. No unmapped private address is introduced.
        normalized=[];intern={};memo={}
        def put(key):
            if key not in intern:intern[key]=len(normalized);normalized.append(key)
            return intern[key]
        def norm(v,row):
            if (v,row) in memo:return memo[v,row]
            n=self.nodes[v];op=n[0]
            if op=='read':
                _,s,i=n;shape=self.ps[s]['shape'];coords=[]
                for extent in reversed(shape):coords.append(i%extent);i//=extent
                check(i==0);coords=list(reversed(coords))
                if shape[0]==rows and coords[0]==row:coords[0]='row'
                key=('read',s,tuple(coords))
            elif op=='literal':key=n
            elif op=='binary':key=(op,n[1],norm(n[2],row),norm(n[3],row))
            elif op=='math':key=(op,n[1],norm(n[2],row))
            else:raise Unmatched()
            result=put(key);memo[v,row]=result;return result
        roots=[]
        for s in outputs:
            width=math.prod(self.ps[s]['shape'][1:]);check(width<=1024)
            first=[norm(self.writes[s,c],0) for c in range(width)]
            for r in range(rows):check([norm(self.writes[s,r*width+c],r) for c in range(width)]==first)
            roots.append((s,first))
        return {'parameters':self.ps,'shape':self.ps[outputs[0]]['shape'],'store':outputs[0], 'expression':{'op':'tile_member_dag','nodes':normalized,'roots':roots}}

def capture(parsed,context,registry):
    ps=parsed['contract']['parameters']
    # Capability gates precede any positional ABI reads or AST interpretation.
    eligible=(ps and all(p['dtype']=='f32' and p['mode'] in ('input','output') and p.get('kind','pointer')=='pointer' for p in ps)
              and any(tile_width(n)==32 for n in walk(parsed['function']) if n.get('kind')=='VarDecl'))
    if eligible:
        try:return Machine(parsed).run()
        except Unmatched:pass
    return serial_rows.capture(parsed,context,registry)

def emit(program,context,registry):
    e=program['expression']
    if e['op']!='tile_member_dag':return serial_rows.emit(program,context,registry)
    ps=program['parameters'];roots=e['roots'];nodes=e['nodes']
    args=', '.join(f"arg{i}: I.{('Out' if p['mode']=='output' else 'In')}[I.f32, {tuple(p['shape'])}]" for i,p in enumerate(ps))
    view=f'arg{roots[0][0]}'
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers(view,('row',))]
    names={}
    def render(v):
        if v in names:return names[v]
        n=nodes[v];op=n[0]
        if op=='literal':text=f'I.f32({n[1]!r})'
        elif op=='read':text=f"arg{n[1]}[{', '.join(str(x) for x in n[2])}]"
        elif op=='binary':text=f'({render(n[2])} {n[1]} {render(n[3])})'
        else:text=f'I.{n[1]}({render(n[2])})'
        name=f'v{v}';names[v]=name;lines.append(f'        {name} = {text}');return name
    for s,rs in roots:
        for r in rs:render(r)
    for s,rs in roots:
        if len(ps[s]['shape'])==1:lines.append(f'        arg{s}[row] = {names[rs[0]]}')
        else:
            # The complete per-column member map was checked above. Retain
            # distinct column results rather than assume a pointwise formula.
            lines.append(f'        for col in I.parallel(arg{s}.dim(1)):')
            value = select_ranges('col', ((col + 1, names[root]) for col, root in enumerate(rs)))
            lines.append(f'            arg{s}[row, col] = {value}')
    return '\n'.join(lines)+'\n'

def register(registry):
    registry.stage('cuda.tile_or_segmented','cuda_ast','pointwise',capture)
    registry.stage('intentdsl.tile_or_segmented','pointwise','intentdsl_source',emit)
