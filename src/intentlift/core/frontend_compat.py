"""Typed declarations for CUDA intrinsics missing from Clang's SDK view."""
import json
from pathlib import Path
import re

from .errors import LiftError, require


RULES_FILE = "frontend_compat.json"
INTRINSIC = r"__[A-Za-z][A-Za-z0-9_]*"
BUILTIN_TYPE = re.compile(r"(?:(?:un)?signed )?(?:char|short|int|long(?: long)?)|long double")
NAMED_TYPE = re.compile(r"(?:::)?[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*")
LOCATION = re.compile(r"^(.+):(\d+):(\d+): (fatal error|error|note): (.*)$")
OVERLOAD = re.compile(rf"no matching function for call to '({INTRINSIC})'")
ARGUMENT = re.compile(r"no known conversion from '([^']+)' to '[^']+' for (\d+)(?:st|nd|rd|th) argument")


def canonical_type(value):
    if not isinstance(value, str):
        return None
    words = value.replace("*", " * ").split()
    pointer = bool(words) and words[-1] == "*"
    if pointer:
        words.pop()
    qualifiers = []
    while words and words[0] in {"const", "volatile"}:
        qualifiers.append(words.pop(0))
    base = " ".join(words)
    if not (BUILTIN_TYPE.fullmatch(base) or NAMED_TYPE.fullmatch(base)):
        return None
    if qualifiers and not pointer or len(set(qualifiers)) != len(qualifiers):
        return None
    return " ".join([*sorted(qualifiers), base, *(["*"] if pointer else [])])


def parse_overloads(text):
    try:
        rows = json.loads(text)
    except ValueError as exc:
        raise LiftError("extension_invalid", "Invalid JSON in frontend compatibility rules",
                        diagnostic_code="cuda_compatibility_rules") from exc
    label = {"diagnostic_code": "cuda_compatibility_rules", "file": RULES_FILE}
    require(isinstance(rows, list) and len(rows) <= 256,
            "Frontend compatibility requires a list of at most 256 declarations", "extension_invalid", **label)
    signatures = set()
    declarations = []
    for index, row in enumerate(rows):
        location = {**label, "rule": index + 1}
        require(isinstance(row, dict) and set(row) == {"name", "result", "parameters"},
                "Expected name, result and parameters for a declaration", "extension_invalid", **location)
        name, result, parameters = row["name"], canonical_type(row["result"]), row["parameters"]
        require(isinstance(name, str) and re.fullmatch(INTRINSIC, name),
                "Expected a CUDA intrinsic identifier", "extension_invalid", **location)
        require(isinstance(parameters, list) and 1 <= len(parameters) <= 8,
                "Expected one to eight parameter types", "extension_invalid", **location)
        types = tuple(canonical_type(value) for value in parameters)
        require(result is not None and all(value not in {None, "void"} for value in types),
                "Unsupported C++ type in frontend compatibility declaration", "extension_invalid", **location)
        signature = name, types
        require(signature not in signatures, "Duplicate CUDA intrinsic overload", "extension_invalid", **location)
        signatures.add(signature)
        declarations.append({"name": name, "result": result, "parameters": list(types)})
    return declarations


def load_overloads(root):
    path = Path(root) / RULES_FILE
    require(not path.is_symlink(), "Frontend compatibility rule file must not be a symlink",
            "extension_invalid", diagnostic_code="cuda_compatibility_rules")
    return parse_overloads(path.read_text()) if path.exists() else []


def missing_overloads(stderr, source, sdk):
    """Return source-local overload failures supported by CUDA SDK candidate notes."""
    failures = []
    sdk = Path(sdk).resolve()
    for line in stderr.splitlines():
        match = LOCATION.fullmatch(line)
        if match is None:
            continue
        path, row, column, level, message = match.groups()
        if level != "note":
            overload = OVERLOAD.fullmatch(message)
            if level != "error" or not overload or Path(path).resolve() != source:
                return []
            failures.append({"name": overload[1], "line": int(row), "column": int(column),
                             "argument_types": {}})
        elif failures and message.startswith("candidate function") and Path(path).resolve().is_relative_to(sdk):
            argument = ARGUMENT.search(message)
            if argument:
                argument_type = canonical_type(argument[1])
                if argument_type is not None:
                    failures[-1]["argument_types"][int(argument[2])] = argument_type
    return failures if all(error["argument_types"] for error in failures) else []


def matching_overloads(rules, failures):
    return [
        rule for rule in rules if any(
            rule["name"] == error["name"] and all(
                0 < position <= len(rule["parameters"]) and rule["parameters"][position - 1] == actual
                for position, actual in error["argument_types"].items()
            )
            for error in failures
        )
    ]


def declarations_header(rules):
    return "".join(
        f'__device__ {rule["result"]} {rule["name"]}({", ".join(rule["parameters"])});\n'
        for rule in rules
    )
