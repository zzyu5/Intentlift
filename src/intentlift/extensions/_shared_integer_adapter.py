"""ABI-category normalization for bounded shared-integer symbolic capture."""
import copy
import traceback
from intentlift.core.errors import require
from . import _shared_integer
from ._cuda_ast import children, qual_type


def capture(parsed,context,registry):
    abi=parsed['contract']['parameters']
    decls=[d for d in children(parsed['function']) if d['kind']=='ParmVarDecl']
    if not (len(abi)==len(decls)==2 and [p['mode'] for p in abi]==['output','input']
            and all(p['dtype']=='i32' and len(p['shape'])==2 and
                    p['name']==d['name'] and qual_type(d).replace('const ','').replace('__restrict','').strip()=='int *'
                    for p,d in zip(abi,decls)) and
            qual_type(decls[1]).startswith('const ')):
        return None
    view=copy.deepcopy(parsed)
    view['contract']['parameters']=[dict(p,kind='pointer') for p in abi]
    for d in children(view['function']):
        if d['kind']=='ParmVarDecl':d['type']['qualType']=qual_type(d).replace('__restrict','').strip()
    def literal(n):
        if n.get('kind')=='IntegerLiteral':return int(n['value'])
        if n.get('kind') in {'ParenExpr','ConstantExpr','ImplicitCastExpr'} and len(children(n))==1:
            if n['kind']=='ImplicitCastExpr' and n.get('castKind') not in {'NoOp','IntegralCast'}:return None
            v=literal(children(n)[0])
            if v is None:return None
            ty=qual_type(n)
            if n['kind']=='ImplicitCastExpr' and n.get('castKind')=='IntegralCast':
                if ty=='unsigned int':return v%(1<<32)
                if ty=='int':return (v+(1<<31))%(1<<32)-(1<<31)
                return None
            return v
        return None
    locals_={d['id'] for d in _shared_integer.walk(view['function']) if d['kind']=='VarDecl'
             and qual_type(d) in {'int','int64_t','long','long long'}}
    def lower(n):
        if not isinstance(n,dict):return
        for item in children(n):lower(item)
        if n.get('kind')=='BinaryOperator' and n.get('opcode')=='/' and len(children(n))==2:
            a,b=(literal(x) for x in children(n))
            ty=qual_type(n)
            if a is not None and b is not None and b!=0 and ty in {'int','unsigned int'}:
                value=(abs(a)//abs(b)) * (-1 if (a<0) != (b<0) else 1)
                lo,hi=(-(1<<31),1<<31) if ty=='int' else (0,1<<32)
                if lo<=value<hi:
                    n.clear();n.update(kind='IntegerLiteral',value=str(value),type={'qualType':ty})
        if n.get('kind')=='CompoundAssignOperator' and n.get('opcode') in {'+=','*=','>>='}:
            lhs,rhs=children(n)
            if lhs.get('kind')=='DeclRefExpr' and lhs.get('referencedDecl',{}).get('id') in locals_:
                original=copy.deepcopy(lhs)
                n.update(kind='BinaryOperator',opcode='=',inner=[lhs,{
                    'kind':'BinaryOperator','opcode':n['opcode'][:-1],'inner':[original,rhs],
                    'type':copy.deepcopy(n['type'])}])
    lower(view['function'])
    try:result=_shared_integer.capture(view,context,registry)
    except ValueError:require(False,'shared schedule diagnostic: '+traceback.format_exc()[-1800:],kind='extension_invalid')
    if result is not None:result['parameters']=abi
    return result
