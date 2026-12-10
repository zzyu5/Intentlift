"""Load fixed independent inputs and expected outputs from a CUDA contract."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from .cases import STORAGE_DTYPES, inputs
from .errors import require
from .reference import Expected, INTEGER_DTYPES, TOLERANCES, evaluate


def output_policies(parameters, overrides):
    outputs = {str(p['position']): p['dtype'] for p in parameters if p['mode'] != 'input'}
    require(isinstance(overrides, dict) and overrides.keys() <= outputs.keys(),
            'verification output policies must identify declared output slots', 'source_contract_invalid')
    policies = {}
    for slot, dtype in outputs.items():
        policy = overrides.get(slot)
        if policy is None:
            if dtype in INTEGER_DTYPES:
                policy = {'mode': 'exact_numeric'}
            else:
                atol, rtol = TOLERANCES[dtype]
                policy = {'mode': 'tolerance', 'atol': atol, 'rtol': rtol}
        require(isinstance(policy, dict), 'output policy must be an object', 'source_contract_invalid')
        if policy.get('mode') == 'exact_numeric':
            require(policy.keys() == {'mode'}, 'invalid exact output policy', 'source_contract_invalid')
        else:
            require(dtype not in INTEGER_DTYPES and policy.get('mode') == 'tolerance'
                    and policy.keys() == {'mode', 'atol', 'rtol'}
                    and all(type(policy[key]) in (int, float) and 0 <= policy[key] < float('inf')
                            for key in ('atol', 'rtol')),
                    'floating tolerance requires finite nonnegative atol and rtol', 'source_contract_invalid')
        policies[slot] = policy
    return policies


def read_case(path):
    try:
        return Path(path).read_bytes()
    except OSError:
        require(False, 'verification case data is unavailable', 'reference_unavailable')


def check_input_ranges(parameters, name, values):
    for parameter in parameters:
        bounds = parameter.get('input_range')
        if bounds is not None:
            slot = parameter['position']
            low, high = int(values[slot].min()), int(values[slot].max())
            require(bounds[0] <= low <= high <= bounds[1], 'verification input violates its declared range',
                    'source_contract_invalid', verification_case=name, parameter=slot,
                    expected=bounds, observed=[low, high])


def decode_case(data, parameters, name):
    input_keys = {f"input_{p['position']}": p for p in parameters if p['mode'] != 'output'}
    expected_keys = {f"expected_{p['position']}": p for p in parameters if p['mode'] != 'input'}
    values, expected = {}, {}
    try:
        with np.load(BytesIO(data), allow_pickle=False) as arrays:
            require(set(arrays.files) == input_keys.keys() | expected_keys.keys(),
                    f'{name} must provide all declared inputs and expected outputs', 'source_contract_invalid')
            for key, parameter in (input_keys | expected_keys).items():
                array = arrays[key]
                dtype = np.dtype(STORAGE_DTYPES[parameter['dtype']])
                if parameter['dtype'] == 'bf16' and array.dtype == np.uint16:
                    array = array.view(dtype)
                require(array.dtype == dtype and array.shape == tuple(parameter['shape']),
                        f'{name}/{key} differs from its CUDA dtype or shape', 'source_contract_invalid')
                slot = parameter['position']
                if key in input_keys:
                    values[slot] = np.ascontiguousarray(array)
                else:
                    expected[slot] = Expected(np.ascontiguousarray(array))
    except (AttributeError, EOFError, OSError, TypeError, ValueError, BadZipFile):
        require(False, f'{name} must be an NPZ archive of numeric arrays', 'source_contract_invalid')
    check_input_ranges(parameters, name, values)
    return values, expected


def configure(contract, verification, base):
    require(isinstance(verification, dict) and verification.keys() <= {'cases', 'outputs'},
            'verification must contain cases and optional output policies', 'source_contract_invalid')
    cases = verification.get('cases')
    require(isinstance(cases, dict) and cases, 'provide at least one independent verification case',
            'reference_unavailable')
    files, digests = {}, {}
    parameters = contract['parameters']
    policies = output_policies(parameters, verification.get('outputs', {}))
    for name, path in cases.items():
        require(re.fullmatch(r'[A-Za-z0-9_-]+', name) and isinstance(path, str) and path,
                'verification cases require a named NPZ file', 'source_contract_invalid')
        path = (base / path).resolve()
        data = read_case(path)
        decode_case(data, parameters, name)
        files[name] = str(path)
        digests[name] = sha256(data).hexdigest()
    contract['case_files'] = files
    contract['validation'] = {
        'comparison': 'independent_reference',
        'reference': {'kind': 'provided_outputs', 'outputs': policies},
        'conditions': list(files), 'case_sha256': digests,
        'equal_nan': True, 'signed_zero': 'numeric_equal',
    }


def validation_cases(contract):
    files = contract.get('case_files')
    if files is None:
        for name, values in inputs(contract):
            check_input_ranges(contract['parameters'], name, values)
            yield name, values, evaluate(contract, values, STORAGE_DTYPES)
        return
    for name, path in files.items():
        data = read_case(path)
        require(sha256(data).hexdigest() == contract['validation']['case_sha256'][name],
                f'verification data changed for {name}', 'source_contract_invalid')
        values, expected = decode_case(data, contract['parameters'], name)
        yield name, values, expected
