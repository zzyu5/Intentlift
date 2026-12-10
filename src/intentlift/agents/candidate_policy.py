"""Reject explicit dispatch on input identity in a candidate extension."""
import ast

from ..core.errors import LiftError


class IdentityDispatch(ast.NodeVisitor):
    def __init__(self, filename):
        self.filename = filename
        self.bindings = {}

    def origin(self, node):
        if isinstance(node, ast.Name):
            if node.id in self.bindings:
                return self.bindings[node.id]
            if node.id in {"context", "ctx", "contract", "request"}:
                return "metadata"
            if node.id == "parsed":
                return "parsed"
        if isinstance(node, ast.Subscript):
            owner, field = node.value, node.slice
        elif isinstance(node, ast.Attribute):
            owner, field = node.value, ast.Constant(node.attr)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "get" and node.args):
            owner, field = node.func.value, node.args[0]
        else:
            return None
        if not isinstance(field, ast.Constant):
            return None
        role, key = self.origin(owner), field.value
        if role == "parsed":
            if key == "contract":
                return "metadata"
            if key == "function":
                return "selected_function"
        if role == "metadata" and key in ("entry", "source", "source_sha256"):
            return key
        if role == "selected_function" and key in ("name", "mangledName"):
            return "entry"
        return None

    def reject_identity(self, node, selectors, use):
        for selector in selectors:
            identity = self.origin(selector)
            if identity in ("entry", "source", "source_sha256"):
                raise LiftError("boundary_required", "candidate selects a conversion by CUDA input identity",
                                candidate_file=self.filename, line=node.lineno,
                                identity_field=identity, use=use)

    def bind(self, target, value):
        if isinstance(target, ast.Name):
            self.bindings[target.id] = self.origin(value)
        elif isinstance(target, (ast.List, ast.Tuple)) and isinstance(value, (ast.List, ast.Tuple)):
            for name, item in zip(target.elts, value.elts):
                self.bind(name, item)

    def visit_Assign(self, node):
        self.generic_visit(node)
        for target in node.targets:
            self.bind(target, node.value)

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        self.bind(node.target, node.value)

    def visit_FunctionDef(self, node):
        saved = self.bindings
        self.bindings = saved.copy()
        params = node.args
        for parameter in (*params.posonlyargs, *params.args, *params.kwonlyargs,
                          params.vararg, params.kwarg):
            if parameter is not None:
                self.bindings.pop(parameter.arg, None)
        try:
            self.generic_visit(node)
        finally:
            self.bindings = saved

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Compare(self, node):
        self.reject_identity(node, (node.left, *node.comparators), "comparison")
        self.generic_visit(node)

    def visit_Match(self, node):
        self.reject_identity(node, (node.subject,), "pattern dispatch")
        self.generic_visit(node)

    def visit_Subscript(self, node):
        self.reject_identity(node, (node.slice,), "lookup key")
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            self.reject_identity(node, node.args[:1], "lookup key")
        self.generic_visit(node)
