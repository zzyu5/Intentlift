"""Prove bounded grid-stride pointwise ownership, including read-modify-write."""
import itertools
import math
import operator
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type, unwrap, assignment
from . import cuda, shared_transpose

INTEGER = {'int': (-(1<<31), 1<<31), 'unsigned int': (0, 1<<32),
           'size_t': (0, 1<<64), 'unsigned long': (0, 1<<64),
           'unsigned long long': (0, 1<<64)}
OPS = {'+':operator.add, '-':operator.sub, '*':operator.mul, '%':operator.mod}

def capture(parsed, context, registry):
    fn, contract = parsed['function'], parsed['contract']
    body = next(x for x in children(fn) if x['kind']=='CompoundStmt')
    statements = children(body)
    if not statements or statements[-1]['kind']!='ForStmt' or any(
            s['kind']!='DeclStmt' for s in statements[:-1]):
        return shared_transpose.capture(parsed, context, registry)
    abi=contract['parameters']; params=[p for p in children(fn) if p['kind']=='ParmVarDecl']
    require(len(abi)==len(params) and len(abi)>=2 and all(
        p['dtype']=='f32' and p['mode'] in {'input','output','inout'} and len(p['shape']) in {1,2}
        and all(type(d)==int and d>0 for d in p['shape']) and p['name']==d['name']
        and qual_type(d).replace('const ','')=='float *'
        and (p['mode']=='input' or not qual_type(d).startswith('const '))
        for p,d in zip(abi,params)), 'grid stride requires compatible f32 views')
    outputs=[i for i,p in enumerate(abi) if p['mode'] in {'output','inout'}]
    require(len(outputs)==1 and contract['shared_mem']==0, 'grid stride requires one independent output')
    shape=tuple(abi[outputs[0]]['shape']); n=math.prod(shape)
    grid,block=contract['grid'],contract['block']
    require(0<n<=1048576 and len(grid)==len(block)==3 and
            all(type(v)==int and 0<v<=1024 for v in grid+block) and
            block[1:]==[1,1] and math.prod(grid)*block[0]<=1048576,
            'grid stride launch outside bounded proof')
    loop=statements[-1]; parts=children(loop)
    require(len(parts)==5 and parts[1]=={} and parts[0]['kind']=='DeclStmt'
            and len(children(parts[0]))==1, 'expected one grid-stride iterator')
    iv=children(parts[0])[0]
    require(iv['kind']=='VarDecl' and len(children(iv))==1 and
            iv.get('storageClass') is None and
            iv.get('type',{}).get('desugaredQualType',qual_type(iv)) in INTEGER,
            'expected an initialized integer grid-stride iterator')
    iv_id=iv['id']
    def ref(node, key):
        node=unwrap(node)
        return node['kind']=='DeclRefExpr' and node['referencedDecl']['id']==key
    cond,step,loop_body=parts[2:]
    require(cond['kind']=='BinaryOperator' and cond.get('opcode')=='<' and
            ref(children(cond)[0],iv_id) and step['kind']=='CompoundAssignOperator'
            and step.get('opcode')=='+=' and ref(children(step)[0],iv_id)
            and loop_body['kind']=='CompoundStmt' and len(children(loop_body))==1,
            'expected exclusive bound and positive additive stride')
    update=children(loop_body)[0]
    compound=update['kind']=='CompoundAssignOperator'
    if compound:
        require(update.get('opcode') in {'+=','-=','*=','/='} and len(children(update))==2,
                'unsupported grid-stride compound assignment')
        dst,value=children(update)
    else:
        dst,value=assignment(update)
    bindings={p['id']:dict(info,slot=i) for i,(p,info) in enumerate(zip(params,abi))}
    def dtype(node):
        return node.get('type',{}).get('desugaredQualType',qual_type(node)).removeprefix('const ')
    def check(value,ty):
        require(ty in INTEGER and INTEGER[ty][0]<=value<INTEGER[ty][1],
                'grid-stride integer expression overflow or unsupported type')
        return value
    def traverse(node):
        yield node
        for c in children(node): yield from traverse(c)
    def evaluate(node,env):
        kind=node['kind']; ty=dtype(node)
        if kind in {'ParenExpr','ConstantExpr','ImplicitCastExpr','CStyleCastExpr'}:
            require(len(children(node))==1 and (kind in {'ParenExpr','ConstantExpr'} or
                node.get('castKind') in {'NoOp','LValueToRValue','IntegralCast'}),
                'unsupported grid-stride integer conversion')
            v=evaluate(children(node)[0],env)
            if kind in {'ImplicitCastExpr','CStyleCastExpr'} and node.get('castKind')=='IntegralCast':
                require(ty in INTEGER,'unsupported integer cast target')
                if INTEGER[ty][0]==0: v %= INTEGER[ty][1]
            return check(v,ty)
        if kind=='IntegerLiteral': return check(int(node['value']),ty)
        if kind=='DeclRefExpr':
            key=node['referencedDecl']['id']
            require(key in env,'unknown integer local in grid-stride loop')
            return check(env[key],ty)
        if kind=='PseudoObjectExpr':
            refs={x.get('referencedDecl',{}).get('name') for x in traverse(node) if x['kind']=='DeclRefExpr'}
            members={x.get('name') for x in traverse(node) if x['kind']=='MemberExpr'}
            require(len(refs)==len(members)==1 and next(iter(refs)) in
                    {'threadIdx','blockIdx','blockDim','gridDim'} and next(iter(members)) in
                    {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},
                    'unsupported grid-stride launch coordinate')
            name=next(iter(refs)); axis='xyz'.index(next(iter(members))[-1])
            return check(env[name][axis],ty)
        require(kind=='BinaryOperator' and node.get('opcode') in OPS and len(children(node))==2,
                'unsupported grid-stride index operation')
        a,b=(evaluate(x,env) for x in children(node)); op=node['opcode']
        require(op!='%' or b>0,'invalid grid-stride remainder')
        return check(OPS[op](a,b),ty)
    def access(node,env,mode):
        node=unwrap(node)
        require(node['kind']=='ArraySubscriptExpr','expected direct grid-stride member access')
        base,idx=children(node); base=unwrap(base)
        require(base['kind']=='DeclRefExpr' and base['referencedDecl']['id'] in bindings,
                'grid-stride access must use an ABI pointer')
        info=bindings[base['referencedDecl']['id']]
        require(info['mode']==mode or (mode=='input' and info['mode']=='inout') or
                (mode=='output' and info['mode']=='inout'),
                'grid-stride member access effect mismatch')
        index=evaluate(idx,env)
        require(0<=index<math.prod(info['shape']),'grid-stride member access outside view')
        return info,index
    executions=[]
    for coord in itertools.product(*(range(g) for g in grid)):
        for lane in range(block[0]):
            env={'blockIdx':coord,'threadIdx':(lane,0,0),'blockDim':tuple(block),'gridDim':tuple(grid)}
            for s in statements[:-1]:
                require(len(children(s))==1,'expected one pure integer declaration')
                d=children(s)[0]
                require(d['kind']=='VarDecl' and dtype(d) in INTEGER and
                        not d.get('storageClass') and len(children(d))==1,
                        'expected initialized integer local')
                env[d['id']]=evaluate(children(d)[0],env)
            pos=evaluate(children(iv)[0],env)
            bound=evaluate(children(cond)[1],env)
            stride=evaluate(children(step)[1],env)
            require(stride>0,'grid-stride increment must be positive')
            while pos<bound:
                require(len(executions)<n,'grid-stride loop stores too many members')
                env[iv_id]=pos
                target,index=access(dst,env,'output')
                require(target['slot']==outputs[0], 'grid-stride loop writes wrong output')
                executions.append((index,dict(env)))
                pos=check(pos+stride,dtype(iv))
    targets=tuple(t for t,_ in executions)
    require(len(targets)==n and sorted(targets)==list(range(n)),
            'grid-stride stores must cover every output exactly once')
    def read(node):
        reads=[]; info=None
        for out,env in executions:
            item,index=access(node,env,'input')
            if info is None: info=item
            require(info['slot']==item['slot'],'inconsistent grid-stride read')
            reads.append(index)
        axes=cuda.member_axes(tuple(reads),tuple(info['shape']),targets,shape,True)
        return {'op':'read','slot':info['slot'],'axes':axes}
    def expression(node):
        node=unwrap(node)
        require(qual_type(node) in {'float','const float'},'grid-stride value must be f32')
        if node['kind']=='ArraySubscriptExpr': return read(node)
        if node['kind']=='FloatingLiteral':
            v=float(node['value']); require(math.isfinite(v),'nonfinite grid-stride literal')
            return {'op':'literal','value':v}
        if node['kind']=='UnaryOperator' and node.get('opcode') in {'+','-'}:
            term=expression(children(node)[0])
            return term if node['opcode']=='+' else {'op':'neg','args':[term]}
        require(node['kind']=='BinaryOperator' and node.get('opcode') in registry.binary
                and len(children(node))==2,'unsupported grid-stride f32 expression')
        op=node['opcode']; rule=registry.binary[op]
        require(rule['spelling']==op,'grid-stride binary operator spelling mismatch')
        return {'op':rule['intent'],'spelling':op,
                'args':[expression(x) for x in children(node)]}
    result=expression(value)
    if compound:
        require(abi[outputs[0]]['mode']=='inout', 'compound assignment requires inout view')
        # The implicit old-value read is at precisely the store address, for
        # every enumerated active iteration, not merely a syntactically similar index.
        old=read(dst)
        require(old['slot']==outputs[0] and old['axes']==tuple(range(len(shape))),
                'compound update must read its own output member')
        op=update['opcode'][:-1]; rule=registry.binary[op]
        require(rule['spelling']==op,'compound grid-stride operator spelling mismatch')
        result={'op':rule['intent'],'spelling':op,'args':[old,result]}
    return {'parameters':abi,'shape':shape,'store':outputs[0], 'expression':result}

def register(registry):
    registry.stage('cuda.grid_stride_pointwise','cuda_ast','pointwise',capture)
