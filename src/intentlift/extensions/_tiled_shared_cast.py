"""Preserve the sole supported integral-to-f32 initializer conversion in ordered reductions."""
from ._cuda_ast import children, qual_type
from intentlift.core.errors import require

def unwrap_f32_initial_value(node, normal_unwrap):
    if node.get('kind')=='ImplicitCastExpr' and node.get('castKind')=='IntegralToFloating':
        require(qual_type(node)=='float' and len(children(node))==1 and qual_type(children(node)[0])=='int',
                'invalid f32 accumulator initializer conversion',kind='capability_missing')
        return normal_unwrap(children(node)[0])
    return normal_unwrap(node)
