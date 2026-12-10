"""Prove synchronized, bounded shared-f32 tile copies and transposes."""
import itertools
import math
import operator
import re
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type, unwrap, assignment
from . import tail_pointwise, cuda

OPS={'+':operator.add,'-':operator.sub,'*':operator.mul,'%':operator.mod}

def walk(node):
    if 'kind' not in node:return
    yield node
    for ch in children(node):yield from walk(ch)

def capture(parsed,context,registry):
    fn,c=parsed['function'],parsed['contract']
    body=next(x for x in children(fn) if x['kind']=='CompoundStmt')
    statements=children(body)
    shared=[x for x in walk(body) if x['kind']=='VarDecl' and any(y['kind']=='CUDASharedAttr' for y in children(x))]
    if not shared:return tail_pointwise.capture(parsed,context,registry)
    if (len(shared)==1 and qual_type(shared[0])=='unsigned char[]' and len(statements)==7
            and statements[3]['kind']=='ForStmt' and statements[5]['kind']=='ForStmt'):
        return cuda.capture(parsed,context,registry)
    if len(shared)==1 and qual_type(shared[0])=='float[]' and len(statements)==6:
        return cuda.capture(parsed,context,registry)
    require(len(shared)==1 and re.fullmatch(r'float\[\d+\]\[\d+\]',qual_type(shared[0])),
            'expected one statically sized shared f32 tile')
    tile=shared[0]; dims=tuple(map(int,re.findall(r'\[(\d+)\]',qual_type(tile))))
    abi=c['parameters'];params=[p for p in children(fn) if p['kind']=='ParmVarDecl']
    require(len(abi)==len(params)==2 and [p['mode'] for p in abi]==['output','input']
            and all(p['dtype']=='f32' and len(p['shape'])==2 and p['name']==d['name']
                    and all(type(v)==int and v>0 for v in p['shape']) for p,d in zip(abi,params))
            and all(qual_type(p).replace('const ','')=='float *' for p in params)
            and qual_type(params[1]).startswith('const '), 'unsupported tile parameter ABI')
    grid,block=c['grid'],c['block']
    require(len(grid)==len(block)==3 and all(type(v)==int and 0<v<=1024 for v in grid+block)
            and grid[2]==block[2]==1 and math.prod(grid)*math.prod(block)<=200000
            and c['shared_mem']==0,'tile launch outside proof bounds')
    ids={p['id']:i for i,p in enumerate(params)}
    def ref(node):
        node=unwrap(node)
        require(node['kind']=='DeclRefExpr','expected direct tile index reference')
        return node['referencedDecl']['id']
    def calc(node,env):
        kind=node['kind']
        if kind in {'ImplicitCastExpr','ParenExpr','ConstantExpr','CStyleCastExpr'}:
            require(len(children(node))==1 and (kind in {'ParenExpr','ConstantExpr'} or
                    node.get('castKind') in {'NoOp','LValueToRValue','IntegralCast'}),
                    'unsupported tile index conversion')
            return calc(children(node)[0],env)
        if kind=='IntegerLiteral':return int(node['value'])
        if kind=='DeclRefExpr':
            key=node['referencedDecl']['id']
            require(key in env,'tile index reads unknown local')
            return env[key]
        if kind=='PseudoObjectExpr':
            names={x.get('referencedDecl',{}).get('name') for x in walk(node) if x['kind']=='DeclRefExpr'}
            members={x.get('name') for x in walk(node) if x['kind']=='MemberExpr'}
            require(len(names)==len(members)==1,'unsupported tile coordinate')
            name=next(iter(names));member=next(iter(members))
            require(name in {'threadIdx','blockIdx'} and member in
                    {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'unsupported launch axis')
            return env[name]['xyz'.index(member[-1])]
        require(kind=='BinaryOperator' and node.get('opcode') in OPS and len(children(node))==2,
                'unsupported integer tile expression')
        a,b=(calc(x,env) for x in children(node))
        require(node['opcode']!='%' or b>0,'invalid index remainder')
        result=OPS[node['opcode']](a,b)
        require(-(1<<31)<=result<(1<<31),'tile index overflow')
        return result
    def access(node,env):
        node=unwrap(node)
        require(node['kind']=='ArraySubscriptExpr','tile copy must use array members')
        indices=[]
        while node['kind']=='ArraySubscriptExpr':
            base,index=children(node);indices.insert(0,calc(index,env));node=unwrap(base)
        ident=ref(node)
        if ident==tile['id']:
            require(len(indices)==2 and all(0<=i<d for i,d in zip(indices,dims)),
                    'shared tile index outside allocation')
            return ('tile',indices[0]*dims[1]+indices[1])
        require(ident in ids and len(indices)==1,'tile copy must use a parameter')
        slot=ids[ident];value=indices[0]
        require(0<=value<math.prod(abi[slot]['shape']),'tile global access outside view')
        return (slot,value)
    def loop(stmt,env):
        require(stmt['kind']=='ForStmt','expected tile copy loop')
        parts=children(stmt)
        require(len(parts)==5 and parts[1]=={},'unsupported tile loop')
        init,_,cond,step,body=parts
        require(init['kind']=='DeclStmt' and len(children(init))==1,'tile loop needs one iterator')
        iv=children(init)[0]
        require(iv['kind']=='VarDecl' and len(children(iv))==1 and calc(children(iv)[0],env)==0,
                'tile iterator must start at zero')
        require(cond['kind']=='BinaryOperator' and cond.get('opcode')=='<' and
                ref(children(cond)[0])==iv['id'],'tile loop bound must be exclusive')
        bound=calc(children(cond)[1],env)
        require(step['kind']=='CompoundAssignOperator' and step.get('opcode')=='+=' and
                ref(children(step)[0])==iv['id'],'tile loop must use an explicit stride')
        stride=calc(children(step)[1],env)
        require(0<bound<=1024 and 0<stride<=bound and body['kind']=='CompoundStmt' and
                len(children(body))==1,'tile loop not a bounded single copy')
        return iv['id'],range(0,bound,stride),children(body)[0]
    def guarded(stmt,env):
        if stmt['kind']!='IfStmt':return stmt
        parts=children(stmt)
        require(len(parts)==2,'tile guard requires a single then branch')
        def predicate(node):
            node=unwrap(node)
            require(node['kind']=='BinaryOperator' and len(children(node))==2,
                    'unsupported tile guard')
            a,b=children(node);op=node['opcode']
            if op=='&&':return predicate(a) and predicate(b)
            require(op in {'<','<=','>','>=','==','!='},'unsupported tile guard comparison')
            x,y=calc(a,env),calc(b,env)
            return {'<':operator.lt,'<=':operator.le,'>':operator.gt,'>=':operator.ge,
                    '==':operator.eq,'!=':operator.ne}[op](x,y)
        if not predicate(parts[0]):return None
        stmt=parts[1]
        if stmt['kind']=='CompoundStmt':
            require(len(children(stmt))==1,'tile guard body must be single copy')
            stmt=children(stmt)[0]
        return stmt
    positions=[i for i,s in enumerate(statements) if s['kind']=='ForStmt']
    require(len(positions)==2,'expected two shared tile copy loops')
    first,second=positions
    require(second==first+2 and second==len(statements)-1,'unexpected effects around tile barrier')
    barrier=statements[first+1]
    require(barrier['kind'] in {'CallExpr','CXXMemberCallExpr'} and
            any(x.get('name')=='sync' or x.get('referencedDecl',{}).get('name')=='sync'
                for x in walk(barrier)) and not any(x['kind']=='ArraySubscriptExpr' for x in walk(barrier)),
            'tile copy must have a group sync barrier')
    def setup(env):
        for stmt in statements[:first]:
            if stmt['kind']=='DeclStmt':
                for decl in children(stmt):
                    if decl['id']==tile['id']:continue
                    if qual_type(decl) in {'int','const int'}:
                        require(len(children(decl))==1,'uninitialized tile local')
                        env[decl['id']]=calc(children(decl)[0],env)
                    else:require('thread_block' in qual_type(decl),'unexpected tile local')
            else:
                dst,value=assignment(stmt);key=ref(dst)
                require(key in env,'unknown tile reassignment')
                env[key]=calc(value,env)
    owners={}
    for coord in itertools.product(*(range(x) for x in grid)):
        staged={};envs=[]
        for lane in itertools.product(*(range(x) for x in block)):
            env={'blockIdx':coord,'threadIdx':lane};setup(env);envs.append(env)
            iv,values,stmt=loop(statements[first],env)
            for i in values:
                e={**env,iv:i};copy=guarded(stmt,e)
                if copy is None:continue
                dst,src=assignment(copy);target,source=access(dst,e),access(src,e)
                require(target[0]=='tile' and source[0]==1 and target not in staged,
                        'tile staging conflicts or reads wrong parameter')
                staged[target]=source
        for env in envs:
            iv,values,stmt=loop(statements[second],env)
            for i in values:
                e={**env,iv:i};copy=guarded(stmt,e)
                if copy is None:continue
                dst,src=assignment(copy);target,source=access(dst,e),access(src,e)
                require(target[0]==0 and source in staged and target not in owners,
                        'tile output conflicts or reads uninitialized shared')
                owners[target]=staged[source]
    rows,cols=abi[0]['shape'];nr,nc=abi[1]['shape'];n=rows*cols
    require(len(owners)==n,'tile stores must cover the whole output')
    identity=(rows,cols)==(nr,nc) and all(owners.get((0,k))==(1,k) for k in range(n))
    transposed=(rows,cols)==(nc,nr) and all(
        owners.get((0,k))==(1,(k%cols)*rows+k//cols) for k in range(n))
    require(identity or transposed,'tile provenance is neither copy nor transpose')
    return {'parameters':abi,'shape':(rows,cols),'store':0,
            'expression':{'op':'read','slot':1,'axes':(0,1) if identity else (1,0)}}

def register(registry):
    registry.stage('cuda.shared_transpose','cuda_ast','pointwise',capture)
