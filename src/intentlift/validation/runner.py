"""Real execution on identical pre-states, compared independently to a CPU reference."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from ..core.errors import LiftError
from ..core.sandbox import CODE_ROOTS
from .cases import STORAGE_DTYPES
from .cuda import CudaProgram
from .dsl import DslProgram
from .errors import require
from .reference import INTEGER_DTYPES
from .verification import validation_cases


UNWRITTEN = {tag: int(np.iinfo(STORAGE_DTYPES[tag]).max) for tag in ('i32', 'i64')}


def ulp_summary(actual, reference):
    unsigned = {2: np.uint16, 4: np.uint32}[actual.dtype.itemsize]
    sign = 1 << (actual.dtype.itemsize * 8 - 1)

    def ordered_bits(values):
        bits = values.view(unsigned).astype(np.int64)
        magnitude = bits & (sign - 1)
        return np.where(bits & sign, sign - magnitude, sign + magnitude)

    distance = np.abs(ordered_bits(actual) - ordered_bits(reference))
    return {'count': int(distance.size), 'median': int(np.quantile(distance, 0.5, method='higher')),
            'p99': int(np.quantile(distance, 0.99, method='higher')), 'max': int(distance.max())}


def compare(actual, expected, policy):
    reference = expected.value
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return {'passed': False, 'reason': 'shape_or_dtype'}
    equal = actual == reference
    detail = {}
    if actual.dtype.kind == 'f' or actual.dtype == STORAGE_DTYPES['bf16']:
        equal |= np.isnan(actual) & np.isnan(reference)
        finite = np.isfinite(actual) & np.isfinite(reference)
        detail['nonfinite_mismatch_count'] = int(np.count_nonzero(~finite & ~equal))
        if finite.any():
            actual_f, reference_f = actual[finite], reference[finite]
            target = np.abs(reference_f.astype(np.float64))
            difference = np.abs(actual_f.astype(np.float64) - reference_f.astype(np.float64))
            relative = np.divide(difference, target, out=np.zeros_like(difference), where=target != 0)
            detail.update(max_abs_error=float(difference.max()),
                          max_rel_error='inf' if np.any((target == 0) & (difference != 0)) else float(relative.max()),
                          ulp=ulp_summary(actual_f, reference_f))
            if policy['mode'] == 'tolerance':
                budget = np.broadcast_to(expected.rounding_budget, actual.shape)[finite]
                equal[finite] = difference <= policy['atol'] + policy['rtol'] * target + budget
    bad = np.flatnonzero(~equal)
    detail.update(passed=not bad.size, mismatch_count=int(bad.size))
    if bad.size:
        index = int(bad[0])
        detail.update(first_mismatch=index, actual_value=str(actual.flat[index]),
                      reference_value=str(reference.flat[index]))
    return detail


def prepare(contract, values, expected, device='cuda'):
    import torch
    floating = {'f16': torch.float16, 'bf16': torch.bfloat16, 'f32': torch.float32}
    signed = {'i32': torch.int32, 'i64': torch.int64}
    result = []
    for i, p in enumerate(contract['parameters']):
        dtype = p['dtype']
        if p['mode'] == 'output' and 'case_files' in contract:
            reference = expected[i].value
            if dtype in INTEGER_DTYPES:
                initial = np.bitwise_not(reference)
            else:
                initial = np.where(np.isnan(reference), 0, np.nan).astype(reference.dtype)
            if dtype == 'bf16':
                value = torch.from_numpy(initial.view(np.int16)).view(torch.bfloat16).to(device=device, copy=True)
            else:
                value = torch.tensor(initial, device=device)
        elif p['mode'] == 'output':
            if dtype in UNWRITTEN:
                # Registered contracts exclude the signed maximum from valid outputs.
                value = torch.full(p['shape'], UNWRITTEN[dtype], dtype=signed[dtype], device=device)
            elif dtype in {'i8', 'u8'}:
                # Every byte is a legal result, so initialize each slot to a different value.
                initial = np.ascontiguousarray(np.bitwise_not(expected[i].value))
                value = torch.tensor(initial, device=device)
            else:
                value = torch.full(p['shape'], float('nan'), dtype=floating[dtype], device=device)
        elif dtype == 'bf16':
            value = torch.from_numpy(values[i].view(np.int16)).view(torch.bfloat16).to(device=device, copy=True)
        else:
            value = torch.tensor(values[i], device=device)
        result.append(value)
    return result


def read_buffer(value, dtype):
    cpu = value.detach().cpu()
    if dtype == 'bf16':
        import torch
        return cpu.view(torch.int16).numpy().view(STORAGE_DTYPES['bf16'])
    return cpu.numpy()


def run(contract, dsl_source, nvcc, work, dsl_backend='cuda'):
    import torch
    work = Path(work).resolve()
    for repository in CODE_ROOTS:
        require(not work.is_relative_to(repository), 'execution artifacts must be outside repositories')
    work.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_TILE_CACHE_DIR'] = str(work / 'cutile_cache')
    artifact = Path(dsl_source).read_bytes()
    (work / 'generated.intent.py').write_bytes(artifact)
    source_digest = hashlib.sha256(artifact).hexdigest()
    source = artifact.decode()
    try:
        if dsl_backend == 'cpu':
            from .cpu import CpuProgram
            dsl = CpuProgram(source, contract, work)
        else:
            dsl = DslProgram(source, contract, work, nvcc)
    except LiftError as exc:
        exc.details.setdefault('stage', 'intentdsl.prepare')
        raise
    cuda = None
    records = []
    try:
        cuda = CudaProgram(contract, nvcc, work)
        for condition, values, expected in validation_cases(contract):
            digest = hashlib.sha256()
            for slot, value in sorted(values.items()):
                digest.update(str(slot).encode())
                digest.update(value.tobytes())
            original = prepare(contract, values, expected)
            converted = prepare(contract, values, expected, device=dsl_backend)
            cuda.run(original)
            dsl.run(converted)
            outputs = []
            for i, p in enumerate(contract['parameters']):
                left = read_buffer(original[i], p['dtype'])
                right = read_buffer(converted[i], p['dtype'])
                if p['mode'] != 'input':
                    if p['mode'] == 'output' and p['dtype'] in UNWRITTEN and 'case_files' not in contract:
                        sentinel = UNWRITTEN[p['dtype']]
                        require(not (left == sentinel).any(),
                                'CUDA did not write all signed integer outputs', 'source_contract_invalid')
                        require(not (right == sentinel).any(),
                                'DSL did not write all signed integer outputs', 'generated_program_invalid')
                    policy = contract['validation']['reference']['outputs'][str(i)]
                    cuda_error = compare(left, expected[i], policy)
                    dsl_error = compare(right, expected[i], policy)
                    np.savez(work / f'{condition}_output_{i}.npz', cuda=left, dsl=right,
                             reference=expected[i].value)
                    outputs.append({'slot': i, 'passed': cuda_error['passed'] and dsl_error['passed'],
                                    'cuda': cuda_error, 'dsl': dsl_error})
                else:
                    require(np.array_equal(left, values[i], equal_nan=True),
                            'original CUDA modified a declared input-only view', 'source_contract_invalid')
                    require(np.array_equal(right, values[i], equal_nan=True),
                            'generated DSL modified an input-only view', 'generated_program_invalid')
            records.append({'condition': condition, 'input_sha256': digest.hexdigest(),
                            'passed': all(o['passed'] for o in outputs), 'outputs': outputs})
    finally:
        dsl.close()
        if cuda is not None:
            cuda.close()
    cuda_passed = all(output['cuda']['passed'] for c in records for output in c['outputs'])
    dsl_passed = all(output['dsl']['passed'] for c in records for output in c['outputs'])
    kind = 'pass'
    if not cuda_passed:
        kind = 'source_result_mismatch'
    elif not dsl_passed:
        kind = 'result_mismatch'
    result = {'ok': cuda_passed and dsl_passed, 'kind': kind,
              'source_sha256': contract['source_sha256'], 'dsl_sha256': source_digest,
              'comparison': contract['validation'], 'conditions': records,
              'dsl_backend': dsl_backend,
              'device': torch.cuda.get_device_name(), 'cuda_arch': cuda.arch, 'evidence': str(work)}
    if kind != 'pass':
        side = 'CUDA' if kind == 'source_result_mismatch' else 'generated DSL'
        result.update(LiftError(kind, f'{side} exceeded the independent reference accuracy contract',
                                stage='validation.compare').record())
    (work / 'report.json').write_text(json.dumps(result, indent=2))
    return result
