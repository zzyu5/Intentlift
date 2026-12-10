"""Literal conversion adapter for the composable cooperative member evaluator."""
from . import cooperative_members as base
from ._cuda_ast import children, qual_type
from intentlift.core.errors import LiftError, require

class Machine(base.Machine):
    def expr(self,n,t):
        if n.get('kind')=='ImplicitCastExpr' and n.get('castKind')=='FloatingCast':
            cs=children(n)
            base.check(len(cs)==1 and qual_type(n)=='float' and cs[0].get('kind')=='FloatingLiteral' and qual_type(cs[0]) in {'float','double'},'literal floating conversion')
            return self.constant(float(cs[0]['value']))
        return super().expr(n,t)

def capture(parsed,context,registry):
    ps=parsed['contract']['parameters'];fn=parsed['function']
    relevant=any(n.get('kind')=='CallExpr' and any(x.get('referencedDecl',{}).get('name')=='reduce' for x in children(children(n)[0])) for n in base.walk(fn) if children(n))
    if relevant and ps and all(p['dtype']=='f32' and p['mode'] in {'input','output'} for p in ps):
        try:return Machine(parsed).capture()
        except base.Unmatched as e:
            try:
                return base.fallback.capture(parsed, context, registry)
            except LiftError as fallback_error:
                if fallback_error.kind != 'capability_missing':
                    raise
                require(False, 'cooperative member proof failed', kind='capability_missing',
                        diagnostic_code='cooperative_member_proof', check=str(e))
    return base.fallback.capture(parsed,context,registry)

def register(registry):
    registry.stage('cuda.cooperative_literals','cuda_ast','pointwise',capture)
