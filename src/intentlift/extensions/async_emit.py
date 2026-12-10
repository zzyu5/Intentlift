"""Emit proved owner tables using ordered-index-safe expressions."""
import math
from . import static_memory as fallback
from .simt_members import need
from ._dsl_emit import parallel_headers, select_ranges

def index(v):return str(v) if v>=0 else f'(0 - {abs(v)})'

def emit(program,context,registry):
    e=program['expression']
    if e['op']!='async_ssa':return fallback.emit(program,context,registry)
    abi=program['parameters'];shape=program['shape'];coords=tuple('i'+str(j) for j in range(len(shape)));out='arg'+str(program['store'])
    anns=', '.join(f"arg{i}: I.{('In' if a['mode']=='input' else 'Out')}[I.{a['dtype']}, {tuple(a['shape'])}]" for i,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*parallel_headers(out,coords)];indent='    '*(len(shape)+1)
    flat=' + '.join(f'{v} * {math.prod(shape[j+1:])}' for j,v in enumerate(coords));lines.append(indent+f'pos = {flat}')
    for i,(op,t,meta,args) in enumerate(e['nodes']):
        if op=='table':
            slot,values=meta
            if slot is None:text='I.cast(I.f32(0.0), I.f16)'
            else:
                runs=[];start=0
                while start<len(values):
                    slope=values[start+1]-values[start] if start+1<len(values) and values[start]>=0 and values[start+1]>=0 else 0
                    end=start+1
                    while end<len(values) and values[end]==values[start]+slope*(end-start) and (values[end]>=0)==(values[start]>=0):end+=1
                    text=index(values[start]) if slope==0 else f'({index(values[start]-slope*start)} + {index(slope)} * pos)'
                    runs.append((end,text));start=end
                lines.append(indent+f'a{i} = {select_ranges("pos",runs)}')
                dims=abi[slot]['shape'];subs=', '.join(f'(a{i} // {math.prod(dims[j+1:])}) % {d}' for j,d in enumerate(dims))
                text=f'arg{slot}[{subs}]'
                if -1 in values:text=f'({text} if a{i} >= 0 else I.cast(I.f32(0.0), I.f16))'
        elif op=='const':text=f'I.f32({meta!r})' if t=='float' else str(meta)
        elif op=='cast':text=f'I.cast(v{args[0]}, I.{"f32" if t=="float" else "f16"})'
        elif op=='binary':text=f'(v{args[0]} {meta} v{args[1]})'
        else:need(False,'unsupported async SSA emission',operation=op)
        lines.append(indent+f'v{i} = {text}')
    lines.append(indent+f"{out}[{', '.join(coords)}] = v{e['root']}")
    return '\n'.join(lines)+'\n'

def register(registry):
    registry.stage('intentdsl.async_tables','pointwise','intentdsl_source',emit)
