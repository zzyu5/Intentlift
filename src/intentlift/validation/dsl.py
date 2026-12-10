"""Independent strict author-language subset, lowered to NVIDIA cuTile.

Reference semantics: typed views, parallel members, per-member arithmetic,
signed integer conversion, and an ordered binary16-to-f32 matrix product.
Unimplemented valid author structures are Bench capability failures.
"""
import ast
import hashlib
import importlib.util
import math
from pathlib import Path
import struct
from ..core.dsl_output import view_dimension
from ..core.errors import LiftError
from .errors import require
from .math_ops import MATH_OPERATIONS, check_math_call


def attr(node, owner, name=None):
    return (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id == owner and (name is None or node.attr == name))


def dimension(node, axis, names, shapes, output_shape):
    reference = view_dimension(node)
    if reference is None:
        return False
    view, dimension_axis = reference
    return (view in names and dimension_axis == axis and len(shapes[names[view]]) > axis
            and shapes[names[view]][axis] == output_shape[axis])


def f32_literal(node):
    try:
        value = ast.literal_eval(node)
        if type(value) not in {int, float}:
            raise ValueError
        value, = struct.unpack('f', struct.pack('f', value))
        if not math.isfinite(value):
            raise ValueError
    except (ValueError, TypeError, OverflowError, struct.error) as exc:
        raise LiftError('generated_program_invalid', 'expected a finite f32 literal') from exc
    return repr(value)


def strict_kernel(node, namespace):
    if attr(node, namespace, 'kernel'):
        return True
    if not isinstance(node, ast.Call) or not attr(node.func, namespace, 'kernel') or node.args:
        return False
    flags = {'numerics': 'source', 'fast_math': False, 'denormal_fp_math': 'ieee'}
    seen = set()
    for keyword in node.keywords:
        if (keyword.arg not in flags or keyword.arg in seen or not isinstance(keyword.value, ast.Constant)
                or type(keyword.value.value) is not type(flags[keyword.arg])
                or keyword.value.value != flags[keyword.arg]):
            return False
        seen.add(keyword.arg)
    return True


def single_assignment(node):
    require(isinstance(node, ast.Assign) and len(node.targets) == 1,
            'expected a single DSL assignment', 'bench_unsupported')
    return node.targets[0], node.value


def is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def rounded_product(lhs, rhs):
    value = f'ct.mul({lhs}, {rhs}, rounding_mode=ct.RoundingMode.RN)'
    # Prevent cuTile's mul+add/sub rewrite from contracting two DSL operations.
    return f'ct.bitcast(ct.bitcast({value}, ct.uint32), ct.float32)'


def ordered_accumulator(body, namespace, views, coordinates, widths, output_shape):
    """Independently check and lower an f32 ordered sum of widened f16 products."""
    initial, loop, final = body
    target, value = single_assignment(initial)
    out, result = single_assignment(final)
    require(len(coordinates) == 2 and isinstance(target, ast.Name)
            and target.id not in views and target.id not in coordinates and target.id != namespace
            and is_name(result, target.id), 'expected a local f32 accumulator and its final store', 'bench_unsupported')
    acc = target.id
    require(isinstance(value, ast.Call) and attr(value.func, namespace, 'f32')
            and len(value.args) == 1 and not value.keywords,
            'expected a finite f32 accumulator initializer', 'bench_unsupported')
    initializer = f32_literal(value.args[0])
    require(isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
            and isinstance(loop.iter, ast.Call) and attr(loop.iter.func, namespace, 'ordered')
            and len(loop.iter.args) == 1 and not loop.iter.keywords and not loop.orelse
            and len(loop.body) == 1, 'expected a zero-based ordered reduction loop', 'bench_unsupported')
    index = loop.target.id
    require(index not in views and index not in {*coordinates, acc, namespace},
            'ordered loop index shadows another binding', 'generated_program_invalid')
    dest, update = single_assignment(loop.body[0])
    require(is_name(dest, acc) and isinstance(update, ast.BinOp)
            and isinstance(update.op, ast.Add) and is_name(update.left, acc)
            and isinstance(update.right, ast.BinOp) and isinstance(update.right.op, ast.Mult),
            'expected an ordered f32 accumulator plus a product', 'bench_unsupported')

    row, col = coordinates
    rows, cols = output_shape
    width_row, width_col = widths

    def factor(cast):
        require(isinstance(cast, ast.Call) and attr(cast.func, namespace, 'cast')
                and len(cast.args) == 2 and not cast.keywords and attr(cast.args[1], namespace, 'f32'),
                'ordered factors must explicitly widen to f32', 'bench_unsupported')
        read = cast.args[0]
        require(isinstance(read, ast.Subscript) and isinstance(read.value, ast.Name)
                and read.value.id in views and isinstance(read.slice, ast.Tuple)
                and len(read.slice.elts) == 2 and all(isinstance(node, ast.Name) for node in read.slice.elts),
                'expected a direct f16 matrix factor', 'bench_unsupported')
        name = read.value.id
        slot, shape, dtype, mode = views[name]
        require(len(shape) == 2 and dtype == 'f16' and mode == 'input',
                'ordered factor must be a read-only f16 matrix', 'bench_unsupported')
        coords = tuple(node.id for node in read.slice.elts)
        if coords == (row, index) and shape[0] == rows:
            axis, count, tile, size = 'row', shape[1], '(tile0, k)', (width_row, 1)
        elif coords == (index, col) and shape[1] == cols:
            axis, count, tile, size = 'col', shape[0], '(k, tile1)', (1, width_col)
        else:
            raise LiftError('generated_program_invalid', 'factor shape or indexing differs from the output domain')
        load = f'ct.load(p{slot}, index={tile}, shape={size}, padding_mode=ct.PaddingMode.ZERO)'
        return name, axis, count, f'ct.astype({load}, ct.float32)'

    left, right = (factor(node) for node in (update.right.left, update.right.right))
    require(left[1] != right[1] and left[2] == right[2],
            'ordered contraction dimensions do not agree', 'generated_program_invalid')
    bound = loop.iter.args[0]
    count = left[2]
    bounds = {(left[0], int(left[1] == 'row')), (right[0], int(right[1] == 'row'))}
    require(isinstance(bound, ast.Call) and isinstance(bound.func, ast.Attribute)
            and bound.func.attr == 'dim' and isinstance(bound.func.value, ast.Name)
            and len(bound.args) == 1 and not bound.keywords
            and isinstance(bound.args[0], ast.Constant) and type(bound.args[0].value) is int
            and (bound.func.value.id, bound.args[0].value) in bounds,
            'ordered loop must cover the full factor reduction axis', 'generated_program_invalid')
    product = rounded_product(left[3], right[3])
    lines = (f'    value = ct.full({widths}, {initializer}, ct.float32)\n'
             f'    for k in range({count}):\n'
             f'        value = ct.add(value, {product}, rounding_mode=ct.RoundingMode.RN)\n')
    return out, lines


def lower(source, contract, scalar=False, cpu=False):
    from .ordered import OrderedKernel

    try:
        module = ast.parse(source)
    except SyntaxError as exc:
        raise LiftError('generated_program_invalid', 'generated DSL is not syntactically valid') from exc
    require(len(module.body) == 2 and isinstance(module.body[0], ast.Import)
            and len(module.body[0].names) == 1 and module.body[0].names[0].name == 'intentdsl',
            'expected IntentDSL import and one kernel', 'generated_program_invalid')
    namespace = module.body[0].names[0].asname or 'intentdsl'
    fn = module.body[1]
    require(isinstance(fn, ast.FunctionDef), 'expected DSL kernel definition', 'generated_program_invalid')
    require(len(fn.decorator_list) == 1 and strict_kernel(fn.decorator_list[0], namespace),
            'executor requires source numerics without fast math or flush to zero', 'bench_unsupported')
    require(not fn.args.posonlyargs and not fn.args.kwonlyargs and not fn.args.defaults
            and fn.args.vararg is None and fn.args.kwarg is None and fn.returns is None,
            'unsupported DSL signature', 'bench_unsupported')
    require(len(fn.args.args) == len(contract['parameters']), 'DSL parameter count mismatch', 'generated_program_invalid')
    names, shapes, modes = {}, [], {}
    directions = {'input': 'In', 'output': 'Out', 'inout': 'InOut'}
    for i, (arg, parameter) in enumerate(zip(fn.args.args, contract['parameters'])):
        ann = arg.annotation
        require(isinstance(ann, ast.Subscript) and attr(ann.value, namespace)
                and isinstance(ann.slice, ast.Tuple) and len(ann.slice.elts) == 2,
                'unsupported DSL type annotation', 'bench_unsupported')
        dtype, shape = ann.slice.elts
        require(attr(dtype, namespace, parameter['dtype']),
                'DSL dtype differs from fixed CUDA contract', 'generated_program_invalid')
        require(ann.value.attr == directions[parameter['mode']], 'DSL effect direction mismatch', 'generated_program_invalid')
        try:
            dims = ast.literal_eval(shape)
        except (ValueError, TypeError) as exc:
            raise LiftError('bench_unsupported', 'symbolic DSL shape not implemented in initial executor') from exc
        require(type(dims) is tuple and all(type(dim) is int for dim in dims)
                and list(dims) == parameter['shape'], 'DSL shape differs from fixed CUDA contract', 'generated_program_invalid')
        names[arg.arg] = i
        modes[arg.arg] = parameter['mode']
        shapes.append(dims)
    if scalar or cpu:
        views = {name: contract['parameters'][i] for name, i in names.items()}
        return OrderedKernel(namespace, fn, views).lower(cpu=cpu)
    outputs = [i for i, p in enumerate(contract['parameters']) if p['mode'] != 'input']
    require(len(outputs) == 1, 'executor requires one observable view', 'bench_unsupported')
    destination = outputs[0]
    output_dtype = contract['parameters'][destination]['dtype']
    output_shape = shapes[destination]
    rank = len(output_shape)
    float_to_int = output_dtype == 'i32' and all(
        p['dtype'] == 'f32' for p in contract['parameters'] if p['mode'] == 'input')
    require(rank <= 2 and (output_dtype == 'f32' or float_to_int),
            'tile executor does not cover this output shape or dtype', 'bench_unsupported')
    body, coordinates = fn.body, []
    for axis in range(rank):
        require(len(body) == 1 and isinstance(body[0], ast.For),
                'expected one nested parallel loop per output axis', 'bench_unsupported')
        loop = body[0]
        require(isinstance(loop.target, ast.Name) and not loop.orelse and isinstance(loop.iter, ast.Call)
                and attr(loop.iter.func, namespace, 'parallel') and len(loop.iter.args) == 1 and not loop.iter.keywords,
                'unsupported DSL iteration domain', 'bench_unsupported')
        require(dimension(loop.iter.args[0], axis, names, shapes, output_shape),
                'parallel must cover the complete output domain', 'bench_unsupported')
        coordinates.append(loop.target.id)
        body = loop.body
    require(len(set(coordinates)) == rank and not (set(coordinates) & names.keys()),
            'parallel coordinates must be distinct and cannot shadow views', 'generated_program_invalid')
    identity = tuple(range(rank))
    max_width = 1024 if rank == 1 else 32
    widths = tuple(min(max_width, 1 << (n - 1).bit_length()) for n in output_shape)
    tiles = tuple(f'tile{axis}' for axis in identity)

    def access(node, store=False):
        require(isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id in names, 'unsupported DSL view access', 'bench_unsupported')
        name = node.value.id
        require(modes[name] in ({'output', 'inout'} if store else {'input', 'inout'}),
                'DSL access violates direction', 'generated_program_invalid')
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        require(len(indices) == rank and all(isinstance(i, ast.Name) and i.id in coordinates for i in indices),
                'expected direct member coordinates', 'bench_unsupported')
        axes = tuple(coordinates.index(i.id) for i in indices)
        require(axes == identity or (rank == 2 and axes == (1, 0) and modes[name] == 'input'),
                'only read-only rank-two views may transpose coordinates', 'bench_unsupported')
        slot = names[name]
        require(shapes[slot] == tuple(output_shape[axis] for axis in axes),
                'view extents do not match the member mapping', 'generated_program_invalid')
        return slot, axes

    operators = {ast.Add: 'add', ast.Mult: 'mul', ast.Sub: 'sub', ast.Div: 'truediv'}
    comparisons = {ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>=', ast.Eq: '==', ast.NotEq: '!='}

    def predicate(node):
        require(isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in comparisons,
                'expected a binary f32 comparison in selection', 'bench_unsupported')
        op = comparisons[type(node.ops[0])]
        return f'({expression(node.left)} {op} {expression(node.comparators[0])})'

    def expression(node):
        if isinstance(node, ast.Subscript):
            slot, axes = access(node)
            require(contract['parameters'][slot]['dtype'] == 'f32',
                    'pointwise arithmetic requires f32 input values', 'bench_unsupported')
            tile_index = ', '.join(tiles[axis] for axis in axes)
            tile_shape = tuple(widths[axis] for axis in axes)
            value = f'ct.load(p{slot}, index=({tile_index},), shape={tile_shape}, padding_mode=ct.PaddingMode.ZERO)'
            return value if axes == identity else f'ct.permute({value}, (1, 0))'
        if isinstance(node, ast.Call) and attr(node.func, namespace, 'f32'):
            require(len(node.args) == 1 and not node.keywords,
                    'expected one f32 literal argument', 'generated_program_invalid')
            return f'ct.full({widths}, {f32_literal(node.args[0])}, ct.float32)'
        if isinstance(node, ast.Call) and attr(node.func, namespace):
            operation = MATH_OPERATIONS.get(node.func.attr)
            if operation is not None and operation.cutile is not None:
                check_math_call(operation, node, LiftError)
                args = ', '.join(expression(arg) for arg in node.args)
                return f'ct.{operation.cutile}({args})'
        if isinstance(node, ast.IfExp):
            return f'ct.where({predicate(node.test)}, {expression(node.body)}, {expression(node.orelse)})'
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            op = operators[type(node.op)]
            lhs, rhs = expression(node.left), expression(node.right)
            if op == 'mul':
                return rounded_product(lhs, rhs)
            return f'ct.{op}({lhs}, {rhs}, rounding_mode=ct.RoundingMode.RN)'
        raise LiftError('bench_unsupported', 'DSL expression outside supported executor subset')

    if len(body) == 3:
        require(output_dtype == 'f32', 'ordered matrix output must be f32', 'generated_program_invalid')
        views = {name: (slot, shapes[slot], contract['parameters'][slot]['dtype'], modes[name])
                 for name, slot in names.items()}
        target, compute = ordered_accumulator(body, namespace, views, coordinates, widths, output_shape)
    else:
        require(len(body) == 1, 'unsupported DSL statements', 'bench_unsupported')
        target, value = single_assignment(body[0])
        if output_dtype == 'i32':
            require(isinstance(value, ast.Call) and attr(value.func, namespace, 'cast')
                    and len(value.args) == 2 and not value.keywords and attr(value.args[1], namespace, 'i32')
                    and isinstance(value.args[0], ast.Subscript),
                    'i32 output requires I.cast of a direct f32 member', 'generated_program_invalid')
            operand = expression(value.args[0])
            # cuTile lowers f32 -> i32 to a conversion rounded toward zero.
            compute = f'    value = ct.astype({operand}, ct.int32)\n'
        else:
            compute = f'    value = {expression(value)}\n'
    slot, _ = access(target, store=True)
    require(slot == destination,
            'DSL must write every declared observable view', 'generated_program_invalid')
    params = ', '.join('p' + str(i) for i in range(len(names)))
    tile_declarations = ''.join(f'    {tile} = ct.bid({axis})\n' for axis, tile in enumerate(tiles))
    tile_index = ', '.join(tiles)
    native = ("import cuda.tile as ct\n\n@ct.kernel\ndef execute(" + params + "):\n"
              + tile_declarations
              + compute
              + f"    ct.store(p{destination}, index=({tile_index},), tile=value)\n")
    grid = tuple((n + width - 1) // width for n, width in zip(output_shape, widths))
    return native, grid + (1,) * (3 - rank)


class DslProgram:
    def __init__(self, source, contract, work, nvcc):
        self.cuda = None
        try:
            native, self.grid = lower(source, contract)
        except LiftError as error:
            if error.kind != 'bench_unsupported':
                raise
            from .cuda import CudaProgram
            native, grid, block = lower(source, contract, scalar=True)
            path = Path(work) / 'dsl_ordered.cu'
            path.write_text(native)
            request = {'source': str(path), 'source_sha256': hashlib.sha256(native.encode()).hexdigest(),
                       'include_dirs': [], 'entry': 'execute', 'grid': grid, 'block': block, 'shared_mem': 0}
            self.cuda = CudaProgram(request, nvcc, work, name='dsl_ordered')
            return
        path = Path(work) / 'dsl_cutile.py'
        path.write_text(native)
        name = 'lift_native_' + hashlib.sha256(native.encode()).hexdigest()
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            self.kernel = module.execute
        except Exception as exc:
            raise LiftError('environment_failure', 'cuTile module preparation failed: ' + type(exc).__name__) from exc

    def run(self, arguments):
        if self.cuda is not None:
            return self.cuda.run(arguments)
        import torch
        import cuda.tile as ct
        try:
            ct.launch(torch.cuda.current_stream(), self.grid, self.kernel, tuple(arguments))
            torch.cuda.synchronize()
        except Exception as exc:
            raise LiftError('environment_failure', 'cuTile compilation/execution failed: ' + str(exc)[:1200]) from exc

    def close(self):
        if self.cuda is not None:
            self.cuda.close()
