"""Keep source-local declaration definitions from a single Clang AST dump."""
import json
from pathlib import Path
import re


def walk(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(node.get("inner", []))


def function_references(root, kinds):
    for node in walk(root):
        ref = node.get("referencedDecl", {})
        if ref.get("kind") in kinds:
            yield ref


def member_references(root, rules):
    for node in walk(root):
        for rule in rules:
            if node.get("kind") != rule["node_kind"] or not node.get("name", "").startswith(rule.get("name_prefix", "")):
                continue
            identity = node.get(rule["field"])
            if isinstance(identity, str) and re.fullmatch(r"0x[0-9a-fA-F]+", identity):
                yield identity


def referenced_ids(root, rules):
    yield from (ref["id"] for ref in function_references(root, rules["function_kinds"]) if "id" in ref)
    yield from member_references(root, rules["member_references"])


def variable_references(root):
    for node in walk(root):
        ref = node.get("referencedDecl", {})
        if ref.get("kind") == "VarDecl":
            yield ref


def may_reference_source_definition(function, source, entry, rules):
    """Avoid a full SDK dump when the entry refers only to its own locals and library declarations."""
    scan_members = [rule for rule in rules["member_references"] if rule["scan"]]
    if scan_members and next(member_references(function, scan_members), None) is not None:
        return True
    names = {ref.get("name") for ref in function_references(function, rules["function_kinds"])}
    if any(
        re.search(rb"\b" + re.escape(name.encode()) + rb"\s*\([^;{}]*\)\s*"
                  rb"(?:const\s*|noexcept\s*)*\{", source)
        for name in names - {None, entry}
    ):
        return True
    local_ids = {node.get("id") for node in walk(function) if node.get("kind") == "VarDecl"}
    return any(ref.get("name") and ref.get("id") not in local_ids
               and re.search(rb"\b" + re.escape(ref["name"].encode()) + rb"\s*=", source)
               for ref in variable_references(function))


def source_declarations(lines, path, source, rules):
    """Stream only full declarations physically located in the primary input.

    Clang's unfiltered JSON contains the entire CUDA SDK. Its object
    indentation lets us discard external declarations before decoding their
    subtrees. All retained declaration IDs come from this same invocation.
    """
    declaration_kinds = {*rules["function_kinds"], *rules["record_kinds"], "VarDecl"}
    kind_lines = {f'"kind": "{kind}",'.encode() for kind in declaration_kinds}
    previous = b""
    for line in lines:
        if line.strip() not in kind_lines or not previous.lstrip().startswith(b'"id": '):
            previous = line
            continue
        identity, kind = previous, line
        location_start = next(lines, b"")
        previous = location_start
        indent = kind[:len(kind) - len(kind.lstrip())]
        if location_start.rstrip() != indent + b'"loc": {':
            continue
        location = []
        for part in lines:
            if part.rstrip() in (indent + b"},", indent + b"}"):
                break
            location.append(part)
        loc = json.loads(b"{" + b"".join(location) + b"}")
        loc = loc.get("expansionLoc", loc)
        offset, length = loc.get("offset"), loc.get("tokLen")
        if ("includedFrom" in loc
                or "file" in loc and Path(loc["file"]).resolve() != path
                or not isinstance(offset, int) or not isinstance(length, int)
                or not 0 <= offset < offset + length <= len(source)):
            continue

        fields = [identity, kind, location_start, *location, indent + b"},\n"]
        close = indent[:-2] + b"}"
        for part in lines:
            if part.rstrip() in (close, close + b","):
                break
            fields.append(part)
        node = json.loads(b"{\n" + b"".join(fields) + b"}")
        name = node.get("name")
        # A compound declaration name can start with a single source token.
        if name and source[offset:offset + length] == name.split(maxsplit=1)[0].encode():
            yield node
        previous = b""


def select_program(declarations, entry, rules):
    definitions = {}
    aliases = {}
    records = []
    entries = []
    constant_defs = {}
    for node in declarations:
        kind = node["kind"]
        if kind == "VarDecl":
            dtype = node.get("type", {}).get("qualType", "")
            if node.get("inner") and (node.get("constexpr") or dtype.startswith("const ") and " *" not in dtype):
                constant_defs[node["id"]] = node
            continue
        if kind in rules["record_kinds"]:
            if node.get("completeDefinition"):
                records.append(node)
            # Retained record declarations can contain inline device methods.
            nested = (item for item in walk(node) if item.get("kind") in rules["function_kinds"])
        else:
            nested = (node,)
        for function in nested:
            identity = function["id"]
            if "previousDecl" in function:
                aliases[identity] = function["previousDecl"]
            if not any(child.get("kind") == "CompoundStmt" for child in function.get("inner", [])):
                continue
            definitions[identity] = function
            if function["kind"] == "FunctionDecl" and function.get("name") == entry:
                entries.append(function)
    if len(entries) != 1:
        return None

    def root_id(identity):
        while identity in aliases:
            identity = aliases[identity]
        return identity

    by_origin = {root_id(identity): node for identity, node in definitions.items()}
    function = entries[0]
    helpers = {}
    pending = [function]
    seen = {function["id"]}
    while pending:
        for identity in referenced_ids(pending.pop(), rules):
            definition = definitions.get(identity) or by_origin.get(root_id(identity))
            if definition is None or definition is function or identity in helpers:
                continue
            helpers[identity] = definition
            if definition["id"] not in seen:
                seen.add(definition["id"])
                pending.append(definition)
    types = {
        value for node in (function, *helpers.values()) for item in walk(node)
        for value in item.get("type", {}).values() if isinstance(value, str)
    }
    records = [record for record in records if any(
        re.search(r"\b" + re.escape(record["name"]) + r"\b", value) for value in types
    )]
    constants = {}
    pending = [function, *helpers.values()]
    while pending:
        for ref in variable_references(pending.pop()):
            identity = ref.get("id")
            if identity in constant_defs and identity not in constants:
                constants[identity] = constant_defs[identity]
                pending.append(constant_defs[identity])
    return function, helpers, records, constants
