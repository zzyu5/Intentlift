"""Bounded proof for direct two-dimensional global tile copies."""
import itertools
import math
import operator
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type, unwrap, assignment

OPS={'+':operator.add,'-':operator.sub,'*':operator.mul}
def walk(n):
    if isinstance(n,dict) and 'kind' in n:
        yield n
        for c in children(n):yield from walk(c)

def capture(parsed,context,registry):
    fn=parsed['function'];body=next(x for x in children(fn) if x['kind']=='CompoundStmt')
    stmts=children(body)
    if not stmts or stmts[-1]['kind']!='ForStmt' or any(s['kind']!='DeclStmt' for s in stmts[:-1]):return None
    parts=children(stmts[-1])
    if len(parts)!=5 or parts[0].get('kind')!='DeclStmt' or parts[1]!={} or parts[4].get('kind')!='CompoundStmt' or len(children(parts[4]))!=1:return None
    update=children(parts[4])[0]
    if update.get('kind')!='BinaryOperator' or update.get('opcode')!='=':return None
    dst,src=assignment(update)
    if any(unwrap(x).get('kind')!='ArraySubscriptExpr' for x in (dst,src)):return None
    c=parsed['contract'];abi=c['parameters'];params=[p for p in children(fn) if p['kind']=='ParmVarDecl']
    if not (len(abi)==len(params)==2 and [p['mode'] for p in abi]==['output','input'] and all(p['dtype']=='f32' and len(p['shape'])==2 and all(type(d)==int and d>0 for d in p['shape']) for p in abi)):return None
    require(all(p['name']==q['name'] and qual_type(q).replace('const ','')=='float *' for p,q in zip(abi,params)) and qual_type(params[1]).startswith('const '),'global tile requires f32 output and const input pointers')
    shape=tuple(abi[0]['shape']);n=math.prod(shape)
    require(shape==tuple(abi[1]['shape']) and 0<n<=1048576 and c['shared_mem']==0,'global tile needs equal bounded unshared views')
    grid,block=c['grid'],c['block']
    require(len(grid)==len(block)==3 and all(type(v)==int and 0<v<=1024 for v in grid+block) and math.prod(grid)*math.prod(block)<=1048576,'global tile launch outside bounded proof')
    def ty(x):return x.get('type',{}).get('desugaredQualType',qual_type(x))
    def integer(x):return ty(x) in {'int','const int','unsigned int','const unsigned int'}
    def ref(x,key):
        x=unwrap(x)
        return x.get('kind')=='DeclRefExpr' and x.get('referencedDecl',{}).get('id')==key
    def calc(x,env):
        k=x['kind']
        require(integer(x),'global tile index must be i32 or unsigned launch coordinate')
        if k in {'ImplicitCastExpr','CStyleCastExpr','ConstantExpr','ParenExpr'}:
            require(len(children(x))==1 and (k in {'ConstantExpr','ParenExpr'} or x.get('castKind') in {'NoOp','LValueToRValue','IntegralCast'}),'unsupported global tile index cast')
            v=calc(children(x)[0],env)
        elif k=='IntegerLiteral':v=int(x['value'])
        elif k=='DeclRefExpr':
            key=x['referencedDecl']['id'];require(key in env,'unknown global tile integer local');v=env[key]
        elif k=='PseudoObjectExpr':
            refs={t.get('referencedDecl',{}).get('name') for t in walk(x) if t['kind']=='DeclRefExpr'}
            members={t.get('name') for t in walk(x) if t['kind']=='MemberExpr'}
            require(len(refs)==len(members)==1,'ambiguous tile launch coordinate')
            name=next(iter(refs));member=next(iter(members))
            require(name in {'blockIdx','threadIdx'} and member in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'unsupported global tile axis')
            v=env[name]['xyz'.index(member[-1])]
        else:
            require(k=='BinaryOperator' and x.get('opcode') in OPS and len(children(x))==2,'unsupported global tile index expression')
            a,b=(calc(z,env) for z in children(x));v=OPS[x['opcode']](a,b)
        require(0<=v<(1<<31),'global tile index intermediate outside nonnegative i32')
        return v
    def access(x,env,slot):
        base,index=children(unwrap(x));base=unwrap(base)
        require(base['kind']=='DeclRefExpr' and base['referencedDecl']['id']==params[slot]['id'],'global tile access must use matching ABI pointer')
        pos=calc(index,env);require(pos<n,'global tile access outside ABI view');return pos
    require(len(children(parts[0]))==1,'global tile requires one iterator')
    iv=children(parts[0])[0]
    require(iv['kind']=='VarDecl' and ty(iv)=='int' and len(children(iv))==1 and not iv.get('storageClass'),'global tile iterator must be initialized i32')
    cond,step=parts[2:4]
    require(cond['kind']=='BinaryOperator' and cond.get('opcode')=='<' and ref(children(cond)[0],iv['id']) and step['kind']=='CompoundAssignOperator' and step.get('opcode')=='+=' and ref(children(step)[0],iv['id']),'global tile loop needs exclusive bound and additive step')
    seen=set()
    for coord in itertools.product(*(range(v) for v in grid)):
        for lane in itertools.product(*(range(v) for v in block)):
            env={'blockIdx':coord,'threadIdx':lane}
            for s in stmts[:-1]:
                require(len(children(s))==1,'global tile requires one local per declaration')
                d=children(s)[0]
                require(d['kind']=='VarDecl' and integer(d) and len(children(d))==1 and not d.get('storageClass'),'unexpected global tile local')
                env[d['id']]=calc(children(d)[0],env)
            start=calc(children(iv)[0],env);bound=calc(children(cond)[1],env);stride=calc(children(step)[1],env)
            require(stride>0,'global tile requires positive stride')
            for i in range(start,bound,stride):
                require(len(seen)<n,'global tile stores exceed view')
                env[iv['id']]=i;target=access(dst,env,0);source=access(src,env,1)
                require(target==source and target not in seen,'global tile source differs or store repeats')
                seen.add(target)
    require(len(seen)==n,'global tile must cover complete output')
    return {'parameters':abi,'shape':shape,'store':0,'expression':{'op':'read','slot':1,'axes':(0,1)}}

def register(registry):
    """Invoked by dot/grid-stride dispatcher, no independent pipeline stage."""
