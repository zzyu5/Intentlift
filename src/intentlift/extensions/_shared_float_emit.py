"""Render the checked shared float DAG and its ordered column multiplexor."""
from ._dsl_emit import parallel_headers


def emit(program,context,registry):
    graph=program['expression'];p=program['parameters']
    args=', '.join(f"arg{i}: I.{('In' if a['mode']=='input' else 'Out' if a['mode']=='output' else 'InOut')}[I.f32, {tuple(a['shape'])}]" for i,a in enumerate(p))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',
           f'def lifted({args}):',*parallel_headers('arg0',('row','col'))]
    nodes=graph['nodes'];used=set()
    def mark(v):
        if not (isinstance(v,tuple) and len(v)==2 and v[0]=='node'):return
        i=v[1]
        if i in used:return
        used.add(i)
        op,vs=nodes[i]
        if op not in ('read','literal','inf'):
            for x in vs:mark(x)
    for v in graph['values']:mark(v)
    def render(v):
        if isinstance(v,tuple) and v[0]=='node':return 'v'+str(v[1])
        if type(v)==int:return f'I.i32({v})'
        raise ValueError('unrenderable float graph value')
    for i,(op,vs) in enumerate(nodes):
        if i not in used:continue
        if op=='read':text=f'arg1[row, {vs[0]}]'
        elif op=='literal':text=f'I.f32({vs[0]!r})'
        elif op=='inf':text='I.inf'
        elif op=='neg':text=f'(-{render(vs[0])})'
        elif op in ('exp','maximum_num'):text=f'I.{op}({", ".join(render(x) for x in vs)})'
        elif op=='select':text=f'({render(vs[1])} if {render(vs[0])} else {render(vs[2])})'
        elif op.startswith('compare_'):text=f'({render(vs[0])} {op[8:]} {render(vs[1])})'
        else:text=f'({render(vs[0])} {op} {render(vs[1])})'
        lines.append(f'            v{i} = {text}')
    vals=[render(x) for x in graph['values']]
    level=0
    while len(vals)>1:
        nxt=[]
        for j in range(0,len(vals),2):
            if j+1==len(vals):nxt.append(vals[j]);continue
            name=f'sel_{level}_{j//2}'
            # Each pair spans 2**level ORIGINAL output columns, including
            # the uneven trailing group. The previous implementation used
            # floor(width / current_group_count), losing the original span.
            boundary=(j+1)<<level
            lines.append(f'            {name} = {vals[j]} if col < {boundary} else {vals[j+1]}')
            nxt.append(name)
        vals=nxt;level+=1
    lines.append(f'            arg0[row, col] = {vals[0]}')
    return '\n'.join(lines)+'\n'
