"""Lower a bounded flattened-launch early exit with pure f32 SSA locals."""
import copy
from ._cuda_ast import children, qual_type, unwrap
from . import tail_pointwise

INVERT={'<':'>=','<=':'>','>':'<=','>=':'<','==':'!=','!=':'=='}
WIDE={'uint64_t','unsigned long','unsigned long long','unsigned long int','long unsigned int'}

def walk(node):
    yield node
    for c in children(node):yield from walk(c)

def strip(n):
    while n.get('kind') in {'ImplicitCastExpr','CStyleCastExpr','ParenExpr'} and len(children(n))==1:n=children(n)[0]
    return n

def builtin(n,name):
    nodes=list(walk(n))
    return n.get('kind')=='PseudoObjectExpr' and {x.get('referencedDecl',{}).get('name') for x in nodes if x.get('kind')=='DeclRefExpr'}=={name} and {x.get('name') for x in nodes if x.get('kind')=='MemberExpr'}=={'__fetch_builtin_x'}

def capture(parsed,context,registry):
    abi=parsed['contract']['parameters']; fn=parsed['function']
    if not abi or any(p['dtype']!='f32' or p['mode'] not in {'input','output'} for p in abi) or sum(p['mode']=='output' for p in abi)!=1:return None
    body=next((s for s in children(fn) if s['kind']=='CompoundStmt'),None)
    if body is None:return None
    stmts=children(body)
    if len(stmts)<3 or stmts[0]['kind']!='DeclStmt' or stmts[1]['kind']!='IfStmt' or stmts[-1]['kind']!='BinaryOperator':return None
    gc=children(stmts[1]);
    if len(gc)!=2 or gc[1]['kind']!='ReturnStmt':return None
    condition=unwrap(gc[0])
    if condition['kind']!='BinaryOperator' or condition.get('opcode') not in INVERT or len(children(condition))!=2:return None
    first=children(stmts[0])
    if len(first)!=1 or first[0]['kind']!='VarDecl' or qual_type(first[0]) not in WIDE or len(children(first[0]))!=1:return None
    idx=first[0]; expr=children(idx)[0]; e=strip(expr)
    if e.get('kind')!='BinaryOperator' or e.get('opcode')!='+':return None
    a,b=map(strip,children(e))
    if a.get('kind')!='BinaryOperator' or a.get('opcode')!='*' or not builtin(b,'threadIdx'):return None
    aa,ab=map(strip,children(a))
    if not (builtin(aa,'blockDim') and builtin(ab,'blockIdx')):return None
    grid,block=parsed['contract']['grid'],parsed['contract']['block']
    if len(grid)!=3 or len(block)!=3 or grid[1:]!=[1,1] or block[1:]!=[1,1] or grid[0]*block[0]>=(1<<32):return None
    # Only an index compared against a bounded integer limit may be narrowed.
    lhs,rhs=children(condition)
    other=rhs if any(n.get('referencedDecl',{}).get('id')==idx['id'] for n in walk(lhs)) else lhs
    if not any(n.get('referencedDecl',{}).get('id')==idx['id'] for n in walk(condition)) or any(n['kind']=='DeclRefExpr' for n in walk(other)):return None
    literals=[int(n['value']) for n in walk(other) if n['kind']=='IntegerLiteral']
    if len(literals)!=1 or not 0<=literals[0]<(1<<32):return None
    rewritten=copy.deepcopy(parsed)
    stmts=children(next(s for s in children(rewritten['function']) if s['kind']=='CompoundStmt'))
    idx=children(stmts[0])[0]
    values={}
    def substitute(n):
        key=n.get('referencedDecl',{}).get('id') if n.get('kind')=='DeclRefExpr' else None
        if key in values and qual_type(n)=='float':
            old=values[key];n.clear();n.update(copy.deepcopy(old))
        else:
            for c in children(n):substitute(c)
    for stmt in stmts[2:-1]:
        if stmt['kind']!='DeclStmt' or len(children(stmt))!=1:return None
        d=children(stmt)[0]
        if d['kind']!='VarDecl' or qual_type(d)!='float' or len(children(d))!=1 or d.get('storageClass'):return None
        initializer=children(d)[0];substitute(initializer);values[d['id']]=initializer
    store=stmts[-1];substitute(store)
    # Only the simple affine launch index has been proved <= grid.x * block.x;
    # narrowing casts and intermediate arithmetic retain exactly their values.
    idx['type']={'qualType':'unsigned int'}
    def narrow(n):
        if qual_type(n) in WIDE:
            if n.get('kind') in {'ImplicitCastExpr','CStyleCastExpr'} and n.get('castKind') not in {'IntegralCast','NoOp','LValueToRValue'}:return False
            if n.get('kind') not in {'ImplicitCastExpr','CStyleCastExpr','BinaryOperator','DeclRefExpr','IntegerLiteral','ParenExpr','ConstantExpr'}:return False
            n['type']={'qualType':'unsigned int'}
        for c in children(n):
            if not narrow(c):return False
        return True
    condition=unwrap(children(stmts[1])[0]);condition['opcode']=INVERT[condition['opcode']]
    if not all(narrow(n) for n in [children(idx)[0],condition,store]):return None
    stmts[1:] = [{'kind':'IfStmt','inner':[condition,{'kind':'CompoundStmt','inner':[store]}]}]
    return tail_pointwise.capture(rewritten,context,registry)
