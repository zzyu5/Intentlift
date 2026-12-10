"""Normalize pure guard constants and semantically inert value wrappers."""
import copy
from ._cuda_ast import children, qual_type
from ._ordered_gather import integer, INTEGER, Miss

def normalize(parsed):
    fn=parsed['function'];body=next((n for n in children(fn) if n.get('kind')=='CompoundStmt'),None)
    if body is None:return parsed
    stmts=children(body)
    if len(stmts)<4 or stmts[0].get('kind')!='DeclStmt':return parsed
    at=next((i for i,s in enumerate(stmts) if s.get('kind')=='IfStmt'),None)
    if at is None or at<1 or any(s.get('kind')!='DeclStmt' for s in stmts[1:at]):return parsed
    constants={}
    for stmt in stmts[1:at]:
        ds=children(stmt)
        if len(ds)!=1 or ds[0].get('kind')!='VarDecl' or qual_type(ds[0]) not in INTEGER or len(children(ds[0]))!=1:return parsed
        d=ds[0]
        try:value=integer(children(d)[0],constants,{'blockDim':{},'blockIdx':{},'threadIdx':{}})
        except (Miss,KeyError,TypeError):return parsed
        if not isinstance(value,int):return parsed
        constants[d['id']]=value
    result=copy.deepcopy(parsed)
    statements=children(next(n for n in children(result['function']) if n['kind']=='CompoundStmt'))
    prior=statements[1:at];condition=statements[at]
    guard=children(condition)
    if len(guard)!=2:return parsed
    if guard[1].get('kind')=='CompoundStmt':
        body=children(guard[1])
        if len(body)!=1 or body[0].get('kind')!='ReturnStmt':return parsed
        guard[1]=body[0]
    elif guard[1].get('kind')!='ReturnStmt':return parsed
    def substitute(n):
        if n.get('kind')=='DeclRefExpr' and n.get('referencedDecl',{}).get('id') in constants:
            v=constants[n['referencedDecl']['id']]
            n.clear();n.update({'kind':'IntegerLiteral','type':{'qualType':'int'},'value':str(v)})
        else:
            for child in children(n):substitute(child)
    substitute(guard[0])
    statements[:at+1]=[statements[0],condition,*prior]
    # A const-qualified float lvalue is read through a checked LValueToRValue
    # conversion. Its value type in the private f32 += is unqualified float.
    def mark_reads(n):
        if n.get('kind')=='ArraySubscriptExpr' and qual_type(n)=='const float':
            n['type']={**n['type'],'qualType':'float'}
        for child in children(n):mark_reads(child)
    mark_reads(statements[-2])
    return result
