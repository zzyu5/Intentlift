"""JSON-only compiler subprocess; executed inside a read-only mount namespace."""
import json
import sys
from .compiler import CUDA_FRONTEND, compile_request, load_registry
from .cuda_input import cuda_dependencies, parse
from .errors import LiftError
from .frontend_compat import RULES_FILE, load_overloads
from .frontend_rules import AST_RULES_FILE, load_ast_rules


EXTENSION_ERROR_KINDS = {
    "capability_missing", "extension_invalid", "generated_program_invalid",
    "input_invalid", "boundary_required", "dsl_expression_obstacle",
    "infrastructure_failure", "environment_failure", "source_compile_failed",
}


def main():
    action = None
    try:
        request = json.load(sys.stdin)
        action = request.get("action")
        if action == "parse":
            root = request["extension_root"]
            result = {"ok": True, "parsed": parse(request["input"], load_overloads(root), load_ast_rules(root))}
        elif action == "cuda_dependencies":
            result = {"ok": True, "paths": cuda_dependencies(request["input"])}
        elif action == "inspect":
            registry, pipeline = load_registry(request["extension_root"])
            result = {"ok": True, **registry.describe(), "pipeline": pipeline}
            result["stages"].insert(0, CUDA_FRONTEND)
            result["frontend_compatibility"] = {"file": RULES_FILE, "overloads": load_overloads(request["extension_root"])}
            result["frontend_ast"] = {"file": AST_RULES_FILE, "rules": load_ast_rules(request["extension_root"])}
        else:
            result = {"ok": True, "dsl": compile_request(request["parsed"], request["extension_root"])}
    except LiftError as exc:
        result = exc.record()
        if action in {"parse", "cuda_dependencies"}:
            result.setdefault("stage", CUDA_FRONTEND["name"])
        elif not isinstance(exc.kind, str) or exc.kind not in EXTENSION_ERROR_KINDS:
            # Extension diagnostics must not become host control-flow signals.
            result["kind"] = "extension_invalid"
            result["details"]["reported_kind"] = str(exc.kind)
    except Exception as exc:
        kind = "infrastructure_failure" if action in {"parse", "cuda_dependencies"} else "extension_invalid"
        result = LiftError(kind, f"{type(exc).__name__}: {exc}").record()
        if action in {"parse", "cuda_dependencies"}:
            result["stage"] = CUDA_FRONTEND["name"]
    json.dump(result, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()
