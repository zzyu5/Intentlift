"""Symbolically execute bounded block-local f32 schedules, preserving dependencies and barriers.

This is a deliberately restricted interpreter of the *resolved* CUDA AST. It
rejects effects it cannot model rather than inferring an operator from its name.
"""
import math
import operator
from intentlift.core.errors import require
from ._dsl_emit import parallel_headers
from ._cuda_ast import children, qual_type, callee, callee_declaration


def check(ok, message):
    require(ok, message, kind='capability_missing')


def bare(n):
    while n.get('kind') in ('ImplicitCastExpr','ParenExpr','ConstantExpr'):
        if n['kind']=='ImplicitCastExpr':
            check(n.get('castKind') in ('LValueToRValue','NoOp','ArrayToPointerDecay','IntegralCast'), 'unsupported float schedule cast')
        check(len(children(n))==1,'unexpected float schedule wrapper')
        n=children(n)[0]
    return n


def fn_call(n):
    ref,args=callee(n)
    decl=callee_declaration(ref)
    return decl['name'],qual_type(decl),args


def typed_float(n):
    return qual_type(n)=='float'


class Simulator:
    def __init__(self, parsed, shared, input_id, output_id, width, rows, lanes, block):
        self.parsed=parsed;self.shared_id=shared['id'];self.size=int(qual_type(shared).split('[')[1][:-1])
        self.input_id=input_id;self.output_id=output_id
        self.width=width;self.rows=rows;self.lanes=lanes;self.block=block
        self.locals=[{} for _ in range(lanes)];self.shared=[None]*self.size
        self.reads=[];self.stores=[];self.nodes=[]

    def node(self,op,*values):
        self.nodes.append((op,values))
        return ('node',len(self.nodes)-1)

    def idx(self,v):
        check(type(v)==int and -(1<<31)<=v<(1<<32),'non-concrete or out-of-range schedule index')
        return v

    def variable(self,n,lane):
        n=bare(n)
        check(n['kind']=='DeclRefExpr','expected bound local reference')
        key=n.get('referencedDecl',{}).get('id')
        check(key in self.locals[lane],'unbound local in float schedule')
        return key

    def location(self,n,lane):
        n=bare(n)
        if n['kind']=='DeclRefExpr':return ('local',lane,self.variable(n,lane))
        check(n['kind']=='ArraySubscriptExpr' and len(children(n))==2,'unsupported float schedule lvalue')
        base,idx=children(n);v=self.idx(self.expr(idx,lane));base=self.expr(base,lane)
        check(isinstance(base,tuple) and base[0]=='ptr','array base is not a checked pointer')
        _,which,offset=base;addr=offset+v
        if which=='shared':check(0<=addr<self.size,'shared access out of bounds')
        else:check(0<=addr<self.rows*self.width,'global access out of bounds')
        return which,lane,addr

    def load(self,loc):
        kind,lane,addr=loc
        if kind=='local':return self.locals[lane][addr]
        if kind=='shared':
            check(self.shared[addr] is not None,'read of uninitialized shared element')
            return self.shared[addr]
        check(kind=='input','reading output or unsupported global memory')
        self.reads.append((lane,addr))
        return self.node('read',addr)

    def store(self,loc,value):
        kind,lane,addr=loc
        if kind=='local':self.locals[lane][addr]=value
        elif kind=='shared':self.shared[addr]=value
        else:
            check(kind=='output','writing input or unsupported global memory')
            self.stores.append((lane,addr,value))

    def expr(self,n,lane):
        n=bare(n);kind=n['kind'];p=children(n)
        if kind=='IntegerLiteral':return self.idx(int(n['value']))
        if kind=='FloatingLiteral':
            check(typed_float(n),'only f32 literals supported')
            return self.node('literal',float(n['value']))
        if kind=='DeclRefExpr':
            id_=n.get('referencedDecl',{}).get('id')
            if id_==self.input_id:return ('ptr','input',0)
            if id_==self.output_id:return ('ptr','output',0)
            if id_==self.shared_id:return ('ptr','shared',0)
            return self.load(('local',lane,self.variable(n,lane)))
        if kind=='PseudoObjectExpr':
            def descend(x):
                yield x
                for c in children(x):yield from descend(c)
            refs={x.get('referencedDecl',{}).get('name') for x in descend(n) if x.get('kind')=='DeclRefExpr'}
            members={x.get('name') for x in descend(n) if x.get('kind')=='MemberExpr'}
            check(len(refs)==len(members)==1 and members=={'__fetch_builtin_x'},'unsupported launch dimension')
            name=next(iter(refs))
            check(name in ('threadIdx','blockIdx','blockDim','gridDim'),'unsupported launch reference')
            return {'threadIdx':lane,'blockIdx':self.block,'blockDim':self.lanes,
                    'gridDim':self.rows}[name]
        if kind=='ArraySubscriptExpr':return self.load(self.location(n,lane))
        if kind=='UnaryOperator':
            check(len(p)==1,'unsupported unary operand')
            if n.get('opcode')=='-':
                v=self.expr(p[0],lane)
                if type(v)==int:return self.idx(-v)
                check(typed_float(n),'unsupported unary float type')
                return self.node('neg',v)
            check(n.get('opcode')=='++','unsupported unary operation')
            loc=self.location(p[0],lane);value=self.idx(self.load(loc)+1);self.store(loc,value)
            return value
        if kind in ('CallExpr','CXXOperatorCallExpr'):
            name,signature,args=fn_call(n)
            if name=='__builtin_inff':
                check(len(args)==0 and typed_float(n) and signature.startswith('float ()'),'invalid infinity builtin')
                return self.node('inf')
            if name in ('expf','fmaxf'):
                check(signature.startswith('float (float'+(', float' if name=='fmaxf' else '')+')')
                      and typed_float(n) and len(args)==(2 if name=='fmaxf' else 1)
                      and all(qual_type(x)=='float' for x in args),'unsupported float math declaration')
                return self.node('exp' if name=='expf' else 'maximum_num',*(self.expr(x,lane) for x in args))
            check(False,'unsupported float schedule call')
        if kind=='BinaryOperator':
            check(len(p)==2,'unsupported binary operands')
            op=n['opcode']
            if op=='=':
                loc=self.location(p[0],lane);value=self.expr(p[1],lane);self.store(loc,value)
                return value
            a,b=(self.expr(x,lane) for x in p)
            if isinstance(a,tuple) and a[0]=='ptr' and type(b)==int and op=='+':
                return ('ptr',a[1],a[2]+b)
            if type(a)==type(b)==int:
                actions={'+':operator.add,'-':operator.sub,'*':operator.mul,'/':lambda x,y:x//y,
                         '<':operator.lt,'>':operator.gt,'>=':operator.ge,'<=':operator.le,
                         '==':operator.eq,'!=':operator.ne,'>>':operator.rshift}
                check(op in actions and not (op=='/' and b==0),'unsupported integer schedule operation')
                return actions[op](a,b)
            check(typed_float(n) or op in ('>','<','==','!=','>=','<='),'unsupported float binary type')
            if op in ('>','<','==','!=','>=','<='):
                check(qual_type(p[0])=='float' and qual_type(p[1])=='float','mixed float comparison')
                return self.node('compare_'+op,a,b)
            check(op in ('+','-','*','/'),'unsupported float binary operation')
            return self.node(op,a,b)
        check(False,'unsupported float schedule expression: '+kind)

    def stmt(self,n,lane):
        kind=n.get('kind')
        if kind=='CompoundStmt':
            for x in children(n):self.stmt(x,lane)
        elif kind=='DeclStmt':
            for d in children(n):
                check(d['kind']=='VarDecl','unexpected local declaration')
                if d['id']==self.shared_id:continue
                check(qual_type(d) in ('int','float','const float *','float *') and len(children(d))==1,
                      'unsupported private declaration')
                self.locals[lane][d['id']]=self.expr(children(d)[0],lane)
        elif kind=='IfStmt':
            p=children(n);check(2<=len(p)<=3,'unexpected conditional')
            cond=self.expr(p[0],lane)
            if type(cond) in (bool,int):
                if cond:self.stmt(p[1],lane)
                elif len(p)==3:self.stmt(p[2],lane)
            else:
                check(len(p)==2,'symbolic else branch unsupported')
                before=self.locals[lane].copy()
                self.stmt(p[1],lane)
                after=self.locals[lane].copy();self.locals[lane]=before
                check(len(self.stores)==0,'symbolic branch writes global memory')
                for key,v in after.items():
                    if key in before and v!=before[key]:
                        self.locals[lane][key]=self.node('select',cond,v,before[key])
        elif kind=='ReturnStmt':
            check(False,'active block returns before write')
        elif kind=='CompoundAssignOperator':
            p=children(n);check(len(p)==2,'compound assignment arity')
            loc=self.location(p[0],lane);a=self.load(loc);b=self.expr(p[1],lane)
            op=n['opcode'];check(op in ('+=','*=','/=','>>='),'unsupported compound assignment')
            if type(a)==type(b)==int:
                check(b!=0 if op=='/=' else True,'zero integer divisor')
                v={'+=':lambda:a+b,'*=':lambda:a*b,'/=':lambda:a//b,'>>=':lambda:a>>b}[op]()
            else:
                check(op in ('+=','*=') and typed_float(n),'unsupported float compound assignment')
                v=self.node(op[:-1],a,b)
            self.store(loc,v)
        elif kind=='BinaryOperator':self.expr(n,lane)
        elif kind=='CallExpr':
            name,signature,args=fn_call(n)
            check(name=='__syncthreads' and signature.startswith('void ()') and not args,'unsupported statement call')
        else:check(False,'unsupported float schedule statement: '+str(kind))

    def sequence(self,body):
        for stmt in children(body):
            if stmt['kind']=='ForStmt':self.loop(stmt)
            elif stmt['kind']=='IfStmt' and any(x['kind']=='ReturnStmt' for x in children(stmt)):
                for lane in range(self.lanes):
                    p=children(stmt);check(len(p)==2 and p[1]['kind']=='ReturnStmt','unsupported early exit')
                    check(not self.expr(p[0],lane),'active block returns')
            else:
                for lane in range(self.lanes):self.stmt(stmt,lane)

    def loop(self,n):
        p=children(n)
        check(len(p)==5 and p[1]=={} and p[0]['kind']=='DeclStmt' and len(children(p[0]))==1,
              'unsupported synchronized for loop')
        iv=children(p[0])[0]
        check(qual_type(iv)=='int' and len(children(iv))==1 and p[4]['kind']=='CompoundStmt',
              'unsupported synchronized loop induction')
        for lane in range(self.lanes):self.locals[lane][iv['id']]=self.expr(children(iv)[0],lane)
        # Every iteration snapshots shared memory: a barrier separates iterations.
        for count in range(4097):
            active=[bool(self.expr(p[2],lane)) for lane in range(self.lanes)]
            check(all(type(x)==bool for x in active),'symbolic loop condition')
            if not any(active):return
            old=self.shared.copy();writes=[]
            for lane in range(self.lanes):
                if not active[lane]:continue
                self.shared=old.copy();self.stmt(p[4],lane)
                writes.extend((i,v) for i,v in enumerate(self.shared) if v!=old[i])
                self.shared=old
                self.stmt(p[3],lane)
            addrs=[i for i,_ in writes]
            check(len(addrs)==len(set(addrs)),'concurrent shared writes collide')
            self.shared=old.copy()
            for i,v in writes:self.shared[i]=v
        check(False,'unbounded float schedule loop')


def capture(parsed,context,registry):
    fn=parsed['function'];c=parsed['contract'];abi=c['parameters']
    args=[x for x in children(fn) if x['kind']=='ParmVarDecl']
    if not (len(abi)==len(args)==2 and [p['mode'] for p in abi]==['output','input']
            and all(p['dtype']=='f32' and len(p['shape'])==2 for p in abi)):
        return None
    body=next((x for x in children(fn) if x['kind']=='CompoundStmt'),None)
    if body is None:return None
    shared=[d for s in children(body) if s['kind']=='DeclStmt' for d in children(s)
            if d['kind']=='VarDecl' and any(a['kind']=='CUDASharedAttr' for a in children(d))]
    if len(shared)!=1 or not qual_type(shared[0]).startswith('float['):return None
    check(abi[0]['shape']==abi[1]['shape'] and all(p['name']==d['name'] for p,d in zip(abi,args))
          and qual_type(args[0]).replace('__restrict','').strip()=='float *'
          and qual_type(args[1]).replace('__restrict','').strip()=='const float *','shared f32 pointer ABI mismatch')
    rows,width=abi[0]['shape'];lanes=c['block'][0]
    check(0<rows<=128 and 0<width<=4096 and 0<lanes<=1024 and lanes&(lanes-1)==0
          and c['grid']==[rows,1,1] and c['block']==[lanes,1,1] and c['shared_mem']==0,
          'unsupported shared float launch')
    graphs=[]
    for block in range(rows):
        sim=Simulator(parsed,shared[0],args[1]['id'],args[0]['id'],width,rows,lanes,block)
        sim.sequence(body)
        writes=[addr for lane,addr,_ in sim.stores]
        check(sorted(writes)==list(range(block*width,(block+1)*width)),
              'shared float output domain or write count mismatch')
        check(all(block*width<=addr<(block+1)*width for _,addr in sim.reads),
              'global read outside owning row')
        graphs.append(sim)
    first=graphs[0]
    # Verify every global read and store, including guards and private indices,
    # in every block. Compare the full symbolic DAG after normalizing row addresses.
    def normalized(sim):
        return (tuple((op,tuple(v-sim.block*width if op=='read' and i==0 else v
                                    for i,v in enumerate(values))) for op,values in sim.nodes),
                tuple((lane,addr-sim.block*width) for lane,addr in sim.reads),
                tuple((lane,addr-sim.block*width,value) for lane,addr,value in sim.stores))
    for sim in graphs[1:]:
        check(normalized(sim)==normalized(first),'block-dependent private index, read, or output expression')
    return {'parameters':abi,'shape':tuple(abi[0]['shape']),'store':0,
            'expression':{'op':'shared_float_graph','nodes':first.nodes,
                          'values':[next(v for lane,addr,v in first.stores if addr==col)
                                    for col in range(width)]}}


def emit(program,context,registry):
    graph=program['expression'];p=program['parameters'];out='arg0';width=p[0]['shape'][1]
    args=', '.join(f"arg{i}: I.{('In' if a['mode']=='input' else 'Out' if a['mode']=='output' else 'InOut')}[I.f32, {tuple(a['shape'])}]"
                   for i,a in enumerate(p))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',
           f'def lifted({args}):',*parallel_headers(out,('row','col'))]
    nodes=graph['nodes'];used=set()
    def mark(v):
        if not (isinstance(v,tuple) and len(v)==2 and v[0]=='node'):return
        i=v[1]
        if i in used:return
        used.add(i)
        op,vs=nodes[i]
        if op not in ('read','literal','inf'):
            for x in vs:mark(x)
    for v in graph['values']:mark(v)
    def render(v):
        if isinstance(v,tuple) and v[0]=='node':return 'v'+str(v[1])
        if type(v)==int:return f'I.i32({v})'
        raise ValueError('unrenderable float graph value')
    for i,(op,vs) in enumerate(nodes):
        if i not in used:continue
        if op=='read':text=f'arg1[row, {vs[0]}]'
        elif op=='literal':text=f'I.f32({vs[0]!r})'
        elif op=='inf':text='I.inf'
        elif op=='neg':text=f'(-{render(vs[0])})'
        elif op in ('exp','maximum_num'):text=f'I.{op}({", ".join(render(x) for x in vs)})'
        elif op=='select':text=f'({render(vs[1])} if {render(vs[0])} else {render(vs[2])})'
        elif op.startswith('compare_'):text=f'({render(vs[0])} {op[8:]} {render(vs[1])})'
        else:text=f'({render(vs[0])} {op} {render(vs[1])})'
        lines.append(f'            v{i} = {text}')
    vals=[render(x) for x in graph['values']]
    # Ordered selection leaves graph values defined exactly once per output element.
    while len(vals)>1:
        nxt=[];span=width//len(vals) if width%len(vals)==0 else 1
        for j in range(0,len(vals),2):
            if j+1==len(vals):nxt.append(vals[j]);continue
            name=f'sel_{len(lines)}';boundary=(j+1)*span
            lines.append(f'            {name} = {vals[j]} if col < {boundary} else {vals[j+1]}')
            nxt.append(name)
        vals=nxt
    lines.append(f'            {out}[row, col] = {vals[0]}')
    return '\n'.join(lines)+'\n'
