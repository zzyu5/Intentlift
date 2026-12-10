"""Reusable IntentDSL source emission for compiler extensions."""
from intentlift.core.dsl_output import dimension_expression


def parallel_headers(view, coordinates, *, grouped=False):
    """Render loop headers for the complete logical coordinates of a view."""
    dimensions = tuple(dimension_expression(view, axis) for axis in range(len(coordinates)))
    if grouped and len(coordinates) > 1:
        return [f"    for {', '.join(coordinates)} in I.parallel(({', '.join(dimensions)})):"]
    return [f"{'    ' * (axis + 1)}for {coord} in I.parallel({bound}):"
            for axis, (coord, bound) in enumerate(zip(coordinates, dimensions))]


def select_ranges(coordinate, alternatives):
    """Emit a balanced selection over proved consecutive, disjoint index ranges."""
    alternatives = tuple(alternatives)
    if not alternatives:
        raise ValueError("range selection requires an observable value")
    ends = (end for end, _ in alternatives)
    previous = 0
    for end in ends:
        if type(end) is not int or end <= previous:
            raise ValueError("range selection endpoints must be strictly increasing positive integers")
        previous = end

    def emit(start, stop):
        if stop - start == 1:
            return alternatives[start][1]
        middle = (start + stop) // 2
        boundary = alternatives[middle - 1][0]
        return f"({emit(start, middle)} if {coordinate} < {boundary} else {emit(middle, stop)})"

    return emit(0, len(alternatives))
