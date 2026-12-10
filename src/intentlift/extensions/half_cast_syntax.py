"""Canonicalize equivalent half typedef and pointer-bitcast syntax."""
import copy
from . import bounded_half
from ._cuda_ast import children, qual_type


def capture(parsed, context, registry):
    abi = parsed['contract']['parameters']
    ps = [p for p in children(parsed['function']) if p.get('kind') == 'ParmVarDecl']
    applicable = (len(ps) == len(abi) and bool(abi)
                  and sum(p['mode'] == 'output' for p in abi) == 1
                  and all(a['dtype'] == 'f16' and a['mode'] in {'input', 'output'}
                          and a['name'] == p.get('name')
                          and bounded_half.ty(p) in {'half *', '__half *'}
                          and not (a['mode'] == 'output' and (qual_type(p) or '').startswith('const '))
                          and 1 <= len(a['shape']) <= 2
                          and all(type(d) is int and d > 0 for d in a['shape'])
                          for p, a in zip(ps, abi)))
    if not applicable: return bounded_half.capture(parsed, context, registry)
    candidate = copy.copy(parsed)
    candidate['function'] = copy.deepcopy(parsed['function'])
    # Declaration attributes are not initializer expressions. CUDAConstantAttr
    # denotes storage placement and does not alter an immutable int value.
    candidate['constants'] = copy.deepcopy(parsed.get('constants', {}))
    for d in candidate['constants'].values():
        d['inner'] = [x for x in children(d) if x.get('kind') != 'CUDAConstantAttr']
    pointers = {'half *', '__half *', 'half2 *', '__half2 *'}
    def canonicalize(n):
        cs = children(n)
        for c in cs: canonicalize(c)
        info = n.get('type', {})
        spelled = info.get('qualType', '')
        canonical = info.get('desugaredQualType')
        aliases = {'half': '__half', 'half2': '__half2',
                   'const half': 'const __half', 'const half2': 'const __half2'}
        if spelled in aliases and canonical == aliases[spelled]:
            info['qualType'] = canonical
        if (n.get('kind') == 'CXXReinterpretCastExpr' and n.get('castKind') == 'BitCast'
                and len(cs) == 1 and bounded_half.ty(n) in pointers
                and bounded_half.ty(cs[0]) in pointers):
            n['kind'] = 'CStyleCastExpr'
    canonicalize(candidate['function'])
    return bounded_half.capture(candidate, context, registry)


def register(registry):
    registry.stage('cuda.half_cast_members', 'cuda_ast', 'pointwise', capture)
