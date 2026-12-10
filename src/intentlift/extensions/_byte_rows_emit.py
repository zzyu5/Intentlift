"""Emit proven per-row dependency graphs without assuming row uniformity."""
import math
from . import _byte_simt as B
from ._dsl_emit import parallel_headers, select_ranges

def emit(program,context,registry):
    e=program['expression']
    if e['op']!='byte_rows': return B.emit(program,context,registry)
    abi=program['parameters']; shape=program['shape']; nodes=e['nodes']; out=program['store']; rank=len(shape)
    coords=tuple('a'+str(i) for i in range(rank-1))+('col',); outer=coords[:-1]
    anns=', '.join(f"arg{s}: I.{'In' if a['mode']=='input' else 'Out'}[I.{a['dtype']}, {tuple(a['shape'])}]" for s,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*parallel_headers(f'arg{out}',outer)]
    indent='    '*(len(outer)+1)
    row=outer[0]
    for a,d in zip(outer[1:],shape[1:-1]): row=f'({row} * {d} + {a})'
    def constant(t,v):
        if t=='float': return ('I.inf' if v>0 else '-I.inf') if math.isinf(v) else f'I.f32({v!r})'
        return str(v)
    def table(domain,vals):
        if len(set(vals))==1: return vals[0]
        # Values are defined at each concrete row in this graph's domain. Extend
        # to other rows with in-bounds values, never with extrapolated addresses.
        pairs=[]
        for j,v in enumerate(vals):
            end=domain[j+1] if j+1<len(domain) else math.prod(shape[:-1])
            if pairs and pairs[-1][1]==v: pairs[-1]=(end,v)
            else: pairs.append((end,v))
        return select_ranges(row,pairs)
    def read_index(domain,values,axis,viewshape):
        for outaxis in range(rank-1):
            if shape[outaxis]>viewshape[axis]: continue
            stride=math.prod(shape[outaxis+1:-1])
            if all(v==(r//stride)%shape[outaxis] for r,v in zip(domain,values)):
                return outer[outaxis]
        return table(domain,[str(v) for v in values])
    for i,(op,t,meta,args) in enumerate(nodes):
        ns=[f'v{a.id}' for a in args]
        if op=='mapped_const': text=table(meta[0],[constant(t,v) for v in meta[1]])
        elif op=='mapped_read':
            s,domain,cs=meta
            ix=[read_index(domain,[c[a] for c in cs],a,abi[s]['shape']) for a in range(len(abi[s]['shape']))]
            text=f"arg{s}[{', '.join(ix)}]"
        elif op=='cast': text=f"I.cast({ns[0]}, I.{'f32' if t=='float' else 'f16'})"
        elif op=='math': text=f'I.{meta}({ns[0]})'
        elif op=='neg': text=f'(-{ns[0]})'
        elif op=='max': text=f'I.maximum_num({ns[0]}, {ns[1]})'
        elif op=='binary': text=f'({ns[0]} {meta} {ns[1]})'
        elif op=='select': text=f'({ns[1]} if {ns[0]} else {ns[2]})'
        elif op=='dot16':
            B.need(t=='float' and len(args)==33,'invalid scalarized MMA node')
            lines.append(indent+f'v{i} = {ns[0]}')
            lines.append(indent+f'for k{i} in I.ordered(16):')
            a=select_ranges(f'k{i}',((j+1,ns[j+1]) for j in range(16)))
            b=select_ranges(f'k{i}',((j+1,ns[j+17]) for j in range(16)))
            lines.append(indent+'    '+f'v{i} = v{i} + I.cast({a}, I.f32) * I.cast({b}, I.f32)')
            continue
        else: B.need(False,'invalid byte row graph operation',op=op)
        lines.append(indent+f'v{i} = {text}')
    lines.append(indent+f'for col in I.parallel(arg{out}.dim({rank-1})):')
    for s,rs in e['stores'].items():
        columns=[select_ranges('col',((j+1,f'v{r.id}') for j,r in enumerate(vs))) for vs in rs]
        text=table(list(range(len(rs))),columns)
        lines.append(indent+'    '+f"arg{s}[{', '.join(coords)}] = {text}")
    return '\n'.join(lines)+'\n'
