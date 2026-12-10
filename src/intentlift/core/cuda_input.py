"""Select and normalize the CUDA definition before running extensions."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from .cuda_declarations import may_reference_source_definition, select_program, source_declarations
from .errors import LiftError, require
from .frontend_compat import RULES_FILE, declarations_header, matching_overloads, missing_overloads
from .frontend_rules import load_ast_rules


def source_bytes(location, source, path):
    begin, end = location.get("begin", {}), location.get("end", {})
    if any("expansionLoc" in endpoint or "includedFrom" in endpoint
           or ("file" in endpoint and Path(endpoint["file"]).resolve() != path)
           for endpoint in (begin, end)):
        return None
    if "offset" not in begin or "offset" not in end or "tokLen" not in end:
        return None
    lo, hi = begin["offset"], end["offset"] + end["tokLen"]
    return source[lo:hi] if 0 <= lo < hi <= len(source) else None


def normalize(node, source, path, entry, function_kinds, source_text_kinds):
    """Keep semantic AST data and the explicit token spelling of resolved callees."""
    if isinstance(node, list):
        for item in node:
            normalize(item, source, path, entry, function_kinds, source_text_kinds)
        return
    if not isinstance(node, dict):
        return

    location = node.pop("range", {})
    node.pop("loc", None)
    node.pop("mangledName", None)
    if node.get("kind") in source_text_kinds:
        spelling = source_bytes(location, source, path)
        if spelling is not None:
            node["source_text"] = spelling.decode("latin-1")
    if node.get("kind") == "FunctionDecl" and node.get("name") == entry:
        del node["name"]
    reference = node.get("referencedDecl", {})
    if (node.get("kind") == "DeclRefExpr"
            and reference.get("kind") in function_kinds
            and not (reference.get("kind") == "FunctionDecl" and reference.get("name") == entry)):
        begin, end = location.get("begin", {}), location.get("end", {})
        if any("expansionLoc" in endpoint for endpoint in (begin, end)):
            node["macro_expanded"] = True
        else:
            spelling = source_bytes(location, source, path)
            if spelling is not None:
                node["spelling"] = b"".join(spelling.split()).decode("latin-1")
    for value in node.values():
        normalize(value, source, path, entry, function_kinds, source_text_kinds)


def cubin_command(nvcc, arch, contract, image):
    command = [nvcc, "--cubin", "-std=c++17", "-O2", "-arch=" + arch, "--fmad=false", "--ftz=false"]
    for directory in contract["include_dirs"]:
        command += ["-I", directory]
    for header in contract.get("force_includes", []):
        command += ["-include", header]
    return [*command, contract["source"], "-o", str(image)]


def retry_intrinsic_overloads(request, path, command, failed, overloads):
    failures = missing_overloads(failed.stderr, path, request["cuda_path"])
    if not failures or "nvcc" not in request:
        return failed, ()
    with TemporaryDirectory(prefix="cuda-compat-") as directory:
        image = Path(directory) / "original.cubin"
        try:
            original = subprocess.run(cubin_command(request["nvcc"], request["arch"], request, image),
                                      capture_output=True, text=True)
        except OSError as exc:
            raise LiftError("environment_failure", "nvcc unavailable for CUDA overload diagnosis",
                            tool="nvcc") from exc
        if original.returncode < 0 or "nvcc fatal" in original.stderr:
            raise LiftError("environment_failure", "nvcc failed during CUDA overload diagnosis",
                            tool="nvcc", diagnostic=original.stderr[-2000:])
        require(original.returncode == 0 and image.is_file(),
                "Original CUDA did not compile with nvcc after Clang overload failure",
                "source_compile_failed", diagnostic=failed.stderr[-2000:], nvcc_diagnostic=original.stderr[-2000:])

        active = matching_overloads(overloads, failures)
        details = {"diagnostic_code": "cuda_intrinsic_overload", "rules_file": RULES_FILE,
                   "intrinsics": failures, "original_nvcc_compiled": True,
                   "diagnostic": failed.stderr[-3000:], "active_overloads": active}
        if not active:
            raise LiftError("capability_missing", "Clang lacks a compatible CUDA intrinsic overload", **details)
        header = Path(directory) / "intrinsic_declarations.h"
        header.write_text(declarations_header(active))
        compatible = subprocess.run([*command[:-1], "-include", str(header), command[-1]],
                                    capture_output=True, text=True)
        if compatible.returncode < 0:
            raise LiftError("environment_failure", "Clang terminated during CUDA overload retry",
                            diagnostic=compatible.stderr[-2000:])
        if compatible.returncode:
            kind = ("capability_missing" if missing_overloads(compatible.stderr, path, request["cuda_path"])
                    else "extension_invalid")
            raise LiftError(kind, "Clang still failed with candidate CUDA intrinsic declarations",
                            **details, compatibility_diagnostic=compatible.stderr[-2500:])
        return compatible, active


def parse_source_program(command, path, source, entry, active_overloads, ast_rules):
    with TemporaryDirectory(prefix="cuda-declarations-") as directory, TemporaryFile() as errors:
        options = command[:-3]
        if active_overloads:
            header = Path(directory) / "intrinsic_declarations.h"
            header.write_text(declarations_header(active_overloads))
            options = [*options, "-include", str(header)]
        with subprocess.Popen([*options, str(path)], stdout=subprocess.PIPE, stderr=errors) as clang:
            declarations = source_declarations(iter(clang.stdout), path, source, ast_rules)
            program = select_program(declarations, entry, ast_rules)
            status = clang.wait()
        errors.seek(0)
        if status:
            raise LiftError("environment_failure", "Clang could not collect source-local CUDA definitions",
                            diagnostic=errors.read().decode(errors="replace")[-2000:])
        return program


def cuda_options(request):
    command = [request["clang"], "-x", "cuda", "--cuda-path=" + request["cuda_path"],
               "--cuda-gpu-arch=" + request["arch"], "--cuda-device-only", "-nocudalib",
               "-Wno-unknown-cuda-version", "-Wno-deprecated-literal-operator", "-std=c++17"]
    for directory in request["include_dirs"]:
        command += ["-I", directory]
    for header in request.get("force_includes", []):
        command += ["-include", header]
    return command


def cuda_dependencies(request):
    """Get the preprocessor's active dependencies for the selected input."""
    path = Path(request["source"]).resolve()
    require(hashlib.sha256(path.read_bytes()).hexdigest() == request["source_sha256"],
            "source changed since the input contract was loaded", "input_invalid")
    result = subprocess.run([*cuda_options(request), "-M", "-MT", "intentlift", str(path)],
                            capture_output=True, text=True)
    require(result.returncode == 0 and result.stdout.startswith("intentlift:"),
            "Clang could not collect dependencies for the current CUDA input", "extension_invalid",
            diagnostic_code="cuda_dependency_discovery_failed", diagnostic=result.stderr[-2000:])
    dependencies = result.stdout.removeprefix("intentlift:").replace("\\\n", " ")
    names = re.findall(r"(?:\\.|[^\\\s])+", dependencies)
    return [re.sub(r"\\(.)", r"\1", name).replace("$$", "$") for name in names]


def parse(request, overloads=(), ast_rules=None):
    if ast_rules is None:
        ast_rules = load_ast_rules(Path(__file__).resolve().parents[1] / "extensions")
    path = Path(request["source"]).resolve()
    source = path.read_bytes()
    require(hashlib.sha256(source).hexdigest() == request["source_sha256"],
            "source changed since Bench described it", "input_invalid")
    command = cuda_options(request)
    command += ["-fsyntax-only", "-Xclang", "-ast-dump=json", "-Xclang",
                "-ast-dump-filter=" + request["entry"], str(path)]
    active_overloads = ()
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        errors = [line for line in result.stderr.splitlines() if "error:" in line]
        warnings = [name for name in ast_rules["retry_warnings"] if any(line.endswith(f"[-W{name}]") for line in errors)]
        if warnings and all(any(line.endswith(f"[-W{name}]") for name in warnings) for line in errors):
            # Retry only warning diagnostics identified by Clang. The original
            # source and the resulting AST still go through independent checks.
            command = [*command[:-3], *(f"-Wno-{name}" for name in warnings), *command[-3:]]
            result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode < 0:
        raise LiftError("environment_failure", "Clang terminated during CUDA parsing",
                        diagnostic=result.stderr[-2000:])
    if result.returncode:
        result, active_overloads = retry_intrinsic_overloads(request, path, command, result, overloads)
    require(result.returncode == 0, "Clang could not parse CUDA", "source_compile_failed",
            diagnostic=result.stderr[-3000:])
    decoder = json.JSONDecoder()
    remaining = result.stdout.lstrip()
    definitions = []
    while remaining:
        node, end = decoder.raw_decode(remaining)
        if node.get("kind") == "FunctionDecl" and node.get("name") == request["entry"]:
            if any(child["kind"] == "CompoundStmt" for child in node.get("inner", [])):
                definitions.append(node)
        remaining = remaining[end:].lstrip()
    require(len(definitions) == 1, "expected exactly one selected CUDA definition", "input_invalid")
    function = definitions[0]
    helpers, records, constants = {}, [], {}
    if may_reference_source_definition(function, source, request["entry"], ast_rules):
        program = parse_source_program(command, path, source, request["entry"], active_overloads, ast_rules)
        if program is not None:
            function, helpers, records, constants = program
    require(hashlib.sha256(path.read_bytes()).hexdigest() == request["source_sha256"],
            "source changed while Clang parsed it", "input_invalid")
    function_kinds = set(ast_rules["function_kinds"])
    source_text_kinds = set(ast_rules["source_text_kinds"])
    for node in (function, helpers, records, constants):
        normalize(node, source, path, request["entry"], function_kinds, source_text_kinds)
    contract = {key: request[key] for key in ("grid", "block", "shared_mem")}
    contract["parameters"] = [
        {key: parameter[key] for key in ("position", "name", "dtype", "shape", "mode", "kind", "input_range")
         if key in parameter}
        for parameter in request["parameters"]
    ]
    return {"function": function, "device_functions": helpers, "records": records,
            "constants": constants, "contract": contract}
