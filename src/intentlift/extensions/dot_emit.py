"""Emit checked warp-local schedules and shared-dot schedules."""
import traceback
from intentlift.core.errors import require
from ._dsl_emit import parallel_headers
from . import intentdsl, _shared_float_emit, _ordered_gather, _ordered_scatter

def select_member(lines, values, coordinate, indent):
    level=0;current=list(values)
    while len(current)>1:
        following=[]
        for pair in range(0,len(current),2):
            if pair+1==len(current):following.append(current[pair]);continue
            name=f'select_{level}_{pair//2}'
            lines.append(f'{indent}{name} = {current[pair]} if {coordinate} < {(pair+1)<<level} else {current[pair+1]}')
            following.append(name)
        current=following;level+=1
    return current[0]

def emit(program,context,registry):
    e=program['expression']
    if e['op']=='tiled_shared_product':
        params=program['parameters'];modes={'input':'In','output':'Out','inout':'InOut'}
        args=', '.join(f"arg{i}: I.{modes[p['mode']]}[I.{p['dtype']}, {tuple(p['shape'])}]" for i,p in enumerate(params))
        out=f"arg{program['store']}";terms=e['terms']
        lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers(out,('row','col')),'            acc = I.f32(0.0)',f'            for k in I.ordered({terms}):',f"                acc = acc + (arg{e['lhs']}[row, k] * arg{e['rhs']}[k, col])",f'            {out}[row, col] = acc']
        return '\n'.join(lines)+'\n'
    if e['op']=='proven_repeat_scatter':return _ordered_scatter.emit(program,context,registry)
    if e['op']=='ordered_gather':
        try:return _ordered_gather.emit(program,context,registry)
        except Exception:
            require(False,'ordered gather emitter diagnostic: '+traceback.format_exc()[-1600:],kind='extension_invalid')
    if e['op']=='shared_float_graph':return _shared_float_emit.emit(program,context,registry)
    if e['op'] in {'vector_components','mixed_vector_tail'}:
        params=program['parameters'];out=f"arg{program['store']}"
        modes={'input':'In','output':'Out','inout':'InOut'}
        args=', '.join(f"arg{i}: I.{modes[p['mode']]}[I.{p['dtype']}, {tuple(p['shape'])}]" for i,p in enumerate(params))
        lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers(out,('i',))]
        def render(x):
            op=x['op']
            if op=='read':return f"arg{x['slot']}[i]"
            if op=='literal':return f"I.f32({x['value']!r})"
            if op=='neg':return f"(-{render(x['args'][0])})"
            if op=='math':return f"I.{x['name']}({', '.join(render(a) for a in x['args'])})"
            return f"({render(x['args'][0])} {x['spelling']} {render(x['args'][1])})"
        members=[render(x) for x in e['components']]
        value=select_member(lines,members,'i % 4','        ')
        if e['op']=='mixed_vector_tail':value=f"({value} if i < {e['cutoff']} else {render(e['tail'])})"
        lines.append(f'        {out}[i] = {value}')
        return '\n'.join(lines)+'\n'
    if e['op']=='shared_integer_graph':
        params=program['parameters']; shape=tuple(params[0]['shape'])
        args=', '.join(f"arg{i}: I.{('In' if p['mode']=='input' else 'Out' if p['mode']=='output' else 'InOut')}[I.i32, {tuple(p['shape'])}]" for i,p in enumerate(params))
        lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers('arg0',('row','col'))]
        seen={}
        def render(x):
            if type(x)==int:return f'I.i32({x})'
            if x[0]=='read':return f'arg1[row, {x[1]}]'
            if x not in seen:
                lhs,rhs=render(x[1]),render(x[2]);name=f'v_{len(seen)}';seen[x]=name
                lines.append(f'            {name} = {lhs} + {rhs}')
            return seen[x]
        values=[render(x) for x in e['values']]
        result=select_member(lines,values,'col','            ')
        lines.append(f'            arg0[row, col] = {result}')
        return '\n'.join(lines)+'\n'
    if e['op']=='warp_locals':
        params=program['parameters'];types={'input':'In','output':'Out','inout':'InOut'}
        args=', '.join(f"arg{i}: I.{types[p['mode']]}[I.{p['dtype']}, {tuple(p['shape'])}]" for i,p in enumerate(params))
        out=f"arg{program['store']}"
        lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers(out,('row','col'))]
        lines.extend('            '+line for line in e['lines'])
        result=select_member(lines,e['values'],'col','            ')
        lines.append(f'            {out}[row, col] = {result}')
        return '\n'.join(lines)+'\n'
    if e['op']!='shared_dot':return intentdsl.emit(program,context,registry)
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',
           'def lifted(arg0: I.In[I.f32, '+str(tuple(program['parameters'][0]['shape']))+'], '
           'arg1: I.In[I.f32, '+str(tuple(program['parameters'][1]['shape']))+'], '
           'arg2: I.Out[I.f32, (1,)]):',*parallel_headers('arg2',('i',))]
    for lane,row in enumerate(e['sources']):
        lines.append(f'        lane_{lane} = I.f32(0.0)')
        for pos in row:lines.append(f'        lane_{lane} = lane_{lane} + (arg0[{pos}] * arg1[{pos}])')
    for level,offset in enumerate(e['offsets']):
        for lane in range(offset):
            a=f'lane_{lane}' if level==0 else f'tree_{level-1}_{lane}'
            b=f'lane_{lane+offset}' if level==0 else f'tree_{level-1}_{lane+offset}'
            lines.append(f'        tree_{level}_{lane} = {a} + {b}')
        if level+1<len(e['offsets']):
            for lane in range(offset,e['lanes']):
                prev=f'lane_{lane}' if level==0 else f'tree_{level-1}_{lane}'
                lines.append(f'        tree_{level}_{lane} = {prev}')
    result=f'tree_{len(e["offsets"])-1}_0' if e['offsets'] else 'lane_0'
    lines.append(f'        arg2[i] = {result}')
    return '\n'.join(lines)+'\n'

def register(registry):registry.stage('intentdsl.dot_or_emit','pointwise','intentdsl_source',emit)
