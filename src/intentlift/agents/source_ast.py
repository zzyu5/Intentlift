"""Compact, paginated views of Clang's resolved AST for the selected CUDA input."""
from itertools import islice

from ..core.errors import LiftError


PAGE_SIZE = 80


def ast_nodes(root):
    pending = [(0, root)]
    while pending:
        depth, node = pending.pop()
        row = {'depth': depth, 'kind': node.get('kind')}
        for key in ('name', 'opcode', 'value', 'castKind', 'spelling', 'source_text', 'isArrow'):
            if key in node:
                row[key] = node[key]
        if node.get('kind', '').endswith('Decl'):
            row['id'] = node.get('id')
        if 'type' in node:
            row['type'] = node['type']
        if 'ctorType' in node:
            row['constructor'] = node['ctorType'].get('qualType')
        if 'referencedMemberDecl' in node:
            row['member'] = node['referencedMemberDecl']
        if 'referencedDecl' in node:
            row['reference'] = node['referencedDecl']
        yield row
        pending.extend((depth + 1, child) for child in reversed(node.get('inner', [])))


def describe_ast(program, definition, offset):
    helpers = program['device_functions']
    nodes = [program['function'], *helpers.values(), *program['records'], *program['constants'].values()]
    if definition == -1:
        return {'ok': True, 'definitions': [
            {'index': index, 'kind': node['kind'], 'name': node.get('name'),
             'type': node.get('type', {}).get('qualType'), 'id': node['id']}
            for index, node in enumerate(nodes)
        ], 'helper_references': {ref: node['id'] for ref, node in helpers.items()}}
    if not 0 <= definition < len(nodes):
        return LiftError('extension_invalid', 'unknown CUDA AST definition index',
                         definition=definition).record()
    page = list(islice(ast_nodes(nodes[definition]), offset, offset + PAGE_SIZE + 1))
    return {'ok': True, 'definition': definition, 'offset': offset, 'nodes': page[:PAGE_SIZE],
            'next_offset': offset + PAGE_SIZE if len(page) > PAGE_SIZE else None}


def describe_structure(program):
    """Bounded evidence from this parse for diagnosing a failed capture."""
    function = program["function"]
    children = function.get("inner", [])
    body = next((node for node in children if node.get("kind") == "CompoundStmt"), {})
    statements = body.get("inner", [])
    parameters = [node for node in children if node.get("kind") == "ParmVarDecl"]
    calls = []
    control_flow = []
    call_kinds = {"CallExpr", "CXXOperatorCallExpr", "CXXMemberCallExpr", "CXXConstructExpr"}
    control_kinds = {"ForStmt", "WhileStmt", "DoStmt", "CXXForRangeStmt", "IfStmt", "SwitchStmt"}

    def describe_value(node):
        value = {"node_kind": node.get("kind"), "type": node.get("type", {}).get("qualType")}
        if "castKind" in node:
            value["cast_kind"] = node["castKind"]
        return value

    def peel_value(node):
        while node.get("kind") in {"ImplicitCastExpr", "ParenExpr"} and len(node.get("inner", [])) == 1:
            node = node["inner"][0]
        return node

    for position, statement in enumerate(statements[:24]):
        pending = [statement]
        while pending and (len(calls) < 32 or len(control_flow) < 12):
            node = pending.pop()
            operands = node.get("inner", [])
            pending.extend(reversed(operands))
            kind = node.get("kind")
            if kind in control_kinds and len(control_flow) < 12:
                control_flow.append({
                    "statement": position + 1,
                    "node_kind": kind,
                    "children": [
                        {"node_kind": child.get("kind"),
                         "statement_kinds": [item.get("kind") for item in child.get("inner", [])[:24]]}
                        if child.get("kind") == "CompoundStmt" else describe_value(child)
                        for child in operands[:12]
                    ],
                })
            if kind not in call_kinds or len(calls) == 32:
                continue
            record = {"statement": position + 1, **describe_value(node)}
            if kind == "CXXConstructExpr":
                record["constructor"] = node.get("ctorType", {}).get("qualType")
            elif operands:
                reference, *operands = operands
                reference = peel_value(reference)
                declaration = reference.get("referencedDecl", {})
                record["callee"] = declaration.get("name", reference.get("name"))
                record["signature"] = (declaration or reference).get("type", {}).get("qualType")
                identity = declaration.get("id") or reference.get("referencedMemberDecl")
                if identity:
                    record["definition_available"] = identity in program.get("device_functions", {})
                if reference.get("kind") == "MemberExpr" and reference.get("inner"):
                    receiver = peel_value(reference["inner"][0])
                    record["receiver"] = describe_value(receiver)
                    if "referencedDecl" in receiver:
                        record["receiver"]["name"] = receiver["referencedDecl"].get("name")
                if "spelling" in reference:
                    record["source_spelling"] = reference["spelling"][:160]
            record["arguments"] = [describe_value(operand) for operand in operands[:6]]
            calls.append(record)

    return {
        "parameters": [
            {"name": node.get("name"), "type": node.get("type", {}).get("qualType"),
             "canonical_type": node.get("type", {}).get("desugaredQualType")}
            for node in parameters[:24]
        ],
        "statement_count": len(statements),
        "statement_kinds": [node.get("kind") for node in statements[:24]],
        "control_flow": control_flow,
        "calls": calls,
        "device_functions": [
            {"name": node["name"], "signature": node.get("type", {}).get("qualType")}
            for node in list(program.get("device_functions", {}).values())[:16]
        ],
        "records": [
            {"name": node["name"], "fields": [
                {"name": field.get("name"), "type": field.get("type", {}).get("qualType")}
                for field in node.get("inner", []) if field.get("kind") == "FieldDecl"
            ][:16]}
            for node in program.get("records", [])[:16]
        ],
        "constants": [
            {"name": node["name"], "type": node.get("type", {}).get("qualType")}
            for node in list(program.get("constants", {}).values())[:16]
        ],
    }
