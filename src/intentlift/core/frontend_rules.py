"""Load declarative AST collection and Clang diagnostic rules."""
import json
from pathlib import Path
import re

from .errors import LiftError, require


AST_RULES_FILE = "frontend_ast.json"
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
WARNING = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
FIELDS = {"function_kinds", "record_kinds", "member_references", "source_text_kinds", "retry_warnings"}


def parse_ast_rules(text):
    details = {"diagnostic_code": "cuda_frontend_rules", "file": AST_RULES_FILE}
    try:
        rules = json.loads(text)
    except ValueError as exc:
        raise LiftError("extension_invalid", "Invalid CUDA frontend rules JSON", **details) from exc
    require(isinstance(rules, dict) and set(rules) == FIELDS,
            "Expected function_kinds, record_kinds, member_references, source_text_kinds and retry_warnings",
            "extension_invalid", **details)
    for field, pattern in (("function_kinds", IDENTIFIER), ("record_kinds", IDENTIFIER),
                           ("source_text_kinds", IDENTIFIER), ("retry_warnings", WARNING)):
        values = rules[field]
        require(isinstance(values, list) and all(isinstance(value, str) and pattern.fullmatch(value) for value in values)
                and len(set(values)) == len(values), f"Invalid entries in {field}", "extension_invalid", **details)
    function_kinds = set(rules["function_kinds"])
    record_kinds = set(rules["record_kinds"])
    require("FunctionDecl" in function_kinds and not function_kinds & record_kinds
            and "VarDecl" not in function_kinds | record_kinds,
            "FunctionDecl must remain a callable declaration and record kinds must be distinct",
            "extension_invalid", **details)
    require(isinstance(rules["member_references"], list), "Expected a list of member references",
            "extension_invalid", **details)
    for index, rule in enumerate(rules["member_references"], 1):
        require(isinstance(rule, dict) and {"node_kind", "field", "scan"} <= set(rule)
                and set(rule) <= {"node_kind", "field", "scan", "name_prefix"}
                and all(isinstance(rule[key], str) and IDENTIFIER.fullmatch(rule[key]) for key in ("node_kind", "field"))
                and type(rule["scan"]) is bool
                and ("name_prefix" not in rule or isinstance(rule["name_prefix"], str) and rule["name_prefix"].strip()),
                "Invalid member reference rule", "extension_invalid", rule=index, **details)
    return rules


def load_ast_rules(root):
    path = Path(root) / AST_RULES_FILE
    details = {"diagnostic_code": "cuda_frontend_rules", "file": AST_RULES_FILE}
    require(path.is_file() and not path.is_symlink(), "Missing or invalid CUDA frontend rules file",
            "extension_invalid", **details)
    return parse_ast_rules(path.read_text())
