"""IntentDSL view dimensions shared by emitters and protected validators."""
import ast


def dimension_expression(view, axis):
    return f"{view}.dim({axis})"


def view_dimension(node):
    """Return the named view and axis from a static dimension reference."""
    if (isinstance(node, ast.Call) and not node.keywords and len(node.args) == 1
            and isinstance(node.func, ast.Attribute) and node.func.attr == 'dim'
            and isinstance(node.func.value, ast.Name)
            and isinstance(node.args[0], ast.Constant) and type(node.args[0].value) is int):
        return node.func.value.id, node.args[0].value
    return None
