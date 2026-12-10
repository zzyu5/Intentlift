"""Normalize harmless Clang constructor and restrict wrappers for vector SSA."""
import copy
from ._cuda_ast import children,qual_type
from . import _vector_members

def capture(parsed,context,registry):
    f=parsed['function']
    stmts=children(next(x for x in children(f) if x['kind']=='CompoundStmt'))
    if len(stmts)!=4 or [s['kind'] for s in stmts]!=['DeclStmt','DeclStmt','IfStmt','ForStmt']:return None
    clone=copy.deepcopy(parsed)
    for param in children(clone['function']):
        if param['kind']=='ParmVarDecl':
            for field in ('qualType','desugaredQualType'):
                if field in param.get('type',{}):param['type'][field]=param['type'][field].replace('__restrict','').replace('  ',' ').strip()
    body=next(x for x in children(clone['function']) if x['kind']=='CompoundStmt')
    branch=children(children(body)[2])[1]
    for statement in children(branch):
        if statement['kind']!='DeclStmt':continue
        for d in children(statement):
            if d['kind']!='VarDecl' or qual_type(d)!='float4' or len(children(d))!=1:continue
            node=children(d)[0]
            if node['kind']=='CXXConstructExpr' and not children(node):
                # An uninitialized private vector contributes no values.
                if node.get('ctorType',{}).get('qualType')=='void () noexcept':d['inner']=[]
                continue
            while node['kind'] in {'ImplicitCastExpr','ExprWithCleanups','MaterializeTemporaryExpr','CXXBindTemporaryExpr'} and len(children(node))==1:
                if node['kind']=='ImplicitCastExpr' and node.get('castKind') not in {'NoOp','LValueToRValue'}:break
                node=children(node)[0]
            if node['kind']=='CXXConstructExpr' and len(children(node))==1:
                arg=children(node)[0]
                while arg['kind'] in {'ImplicitCastExpr','MaterializeTemporaryExpr','CXXBindTemporaryExpr'} and len(children(arg))==1:
                    if arg['kind']=='ImplicitCastExpr' and arg.get('castKind') not in {'NoOp','LValueToRValue'}:break
                    arg=children(arg)[0]
                if arg['kind']=='ArraySubscriptExpr':d['inner']=[{'kind':'CXXConstructExpr','inner':[arg]}]
    return _vector_members.capture(clone,context,registry)
