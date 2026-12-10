"""Compose packed/typed grid members and segmented reduction with fallback."""
import copy
from . import _segmented_shared_dot, dot_reduction, dot_emit, _typed_grid_members, _packed_half_members, _float_vector_tile
from ._cuda_ast import children, qual_type, walk
from intentlift.core.errors import require
from ._dsl_emit import parallel_headers

def capture(parsed, context, registry):
    fn=parsed['function'];abi=parsed['contract']['parameters']
    if (len(abi)==2 and [a['mode'] for a in abi]==['input','output']
        and all(a['dtype']=='f32' for a in abi)):
        tiled=_float_vector_tile.capture(parsed,context,registry)
        if tiled is not None:return tiled
    if (len(abi)==2 and [a['mode'] for a in abi]==['inout','input']
        and all(a['dtype']=='f16' for a in abi)
        and any(n.get('kind')=='CStyleCastExpr' and n.get('castKind')=='BitCast'
                and qual_type(n) in {'half2 *','__half2 *'} for n in walk(fn))):
        packed=_packed_half_members.capture(parsed,context,registry)
        if packed is not None:return packed
    body=next((x for x in children(fn) if x.get('kind')=='CompoundStmt'),None)
    ss=children(body) if body else []
    loop=children(ss[-1]) if ss and ss[-1].get('kind')=='ForStmt' else []
    if not (len(loop)==5 and loop[0].get('kind')!='DeclStmt'):
        typed=_typed_grid_members.capture(parsed,context,registry)
        if typed is not None:return typed
    if len(abi)==3 and [p['mode'] for p in abi]==['output','input','input'] and all(p['dtype']=='f32' for p in abi):
        if len(ss)==3 and ss[2]['kind']=='ForStmt':
            candidate=copy.copy(parsed);candidate['function']=copy.deepcopy(fn)
            def remove_comments(node):
                if isinstance(node,dict) and 'inner' in node:
                    node['inner']=[x for x in node['inner'] if x.get('kind')!='FullComment']
                    for x in node['inner']:remove_comments(x)
            remove_comments(candidate['function'])
            original=_segmented_shared_dot.integer_expr
            def checked_integer(node,env):
                if qual_type(node)=='float' and node.get('kind')=='ImplicitCastExpr' and node.get('castKind')=='IntegralToFloating' and len(children(node))==1:
                    literal=children(node)[0]
                    require(literal.get('kind')=='IntegerLiteral' and qual_type(literal)=='int' and int(literal['value'])==0,'lane accumulator must start at f32 zero',kind='capability_missing')
                    return 0
                if node.get('kind')=='BinaryOperator' and node.get('opcode') in ('/','+','-','*') and len(children(node))==2:
                    x,y=(checked_integer(z,env) for z in children(node));o=node['opcode']
                    require(o!='/' or y>0 and x>=0,'unsigned integer schedule division requires nonnegative operands',kind='capability_missing')
                    v={'/':lambda:x//y,'+':lambda:x+y,'-':lambda:x-y,'*':lambda:x*y}[o]()
                    require(-(1<<31)<=v<(1<<31),'integer schedule overflow',kind='capability_missing')
                    return v
                return original(node,env)
            _segmented_shared_dot.integer_expr=checked_integer
            try:result=_segmented_shared_dot.capture(candidate,context,registry)
            finally:_segmented_shared_dot.integer_expr=original
            if result is not None:return result
    return dot_reduction.capture(parsed,context,registry)

def emit(program,context,registry):
    e=program['expression']
    if e['op']=='float_vector_tile':return _float_vector_tile.emit(program)
    if e['op']=='packed_half_member':return _packed_half_members.emit(program)
    if e['op']=='typed_grid_member':
        ps=program['parameters'];out=f"arg{program['store']}"
        args=', '.join(f"arg{i}: I.{('Out' if p['mode']=='output' else 'In' if p['mode']=='input' else 'InOut')}[I.{p['dtype']}, {tuple(p['shape'])}]" for i,p in enumerate(ps))
        coords=tuple(f'i{j}' for j in range(len(program['shape'])))
        def render(x):
            op=x['op']
            if op=='read':return f"arg{x['slot']}[{', '.join(coords[a] for a in x['axes'])}]"
            if op=='literal':return f"I.f32({x['value']!r})"
            if op=='cast':return f"I.cast({render(x['args'][0])}, I.{x['dtype']})"
            if op=='math':return f"I.{x['name']}({', '.join(render(a) for a in x['args'])})"
            require('spelling' in x and len(x['args'])==2,'unknown typed member expression',kind='extension_invalid')
            return f"({render(x['args'][0])} {x['spelling']} {render(x['args'][1])})"
        lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers(out,coords)]
        lines.append('    '*(len(coords)+1)+f"{out}[{', '.join(coords)}] = {render(e['value'])}")
        return '\n'.join(lines)+'\n'
    if e['op']!='segmented_shared_dot':return dot_emit.emit(program,context,registry)
    ps=program['parameters'];args=', '.join(f"arg{i}: I.{('Out' if p['mode']=='output' else 'In' if p['mode']=='input' else 'InOut')}[I.{p['dtype']}, {tuple(p['shape'])}]" for i,p in enumerate(ps))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers('arg0',('row',))]
    capacity,width=e['capacity'],e['width']
    for lane in range(capacity):
        name=f'lane_{lane}';lines.append(f'        {name} = I.f32(0.0)')
        for col in range(lane,width,capacity):lines.append(f'        {name} = {name} + (arg{e["lhs"]}[row, {col}] * arg{e["rhs"]}[row, {col}])')
    previous=[f'lane_{lane}' for lane in range(capacity)];offset=capacity//2;level=0
    while offset:
        current=[]
        for lane in range(offset):
            name=f'tree_{level}_{lane}';lines.append(f'        {name} = {previous[lane]} + {previous[lane+offset]}');current.append(name)
        previous=current;offset//=2;level+=1
    lines.append(f'        arg0[row] = {previous[0]}')
    return '\n'.join(lines)+'\n'

def register(registry):
    registry.stage('cuda.segmented_dot_or_grid_stride','cuda_ast','pointwise',capture)
    registry.stage('intentdsl.segmented_dot_or_emit','pointwise','intentdsl_source',emit)
