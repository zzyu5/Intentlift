"""Bind one input contract to the trusted validation worker for a run."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from ..core.errors import LiftError, require
from ..core.sandbox import SOURCE_ROOT


REPAIRABLE_OUTPUT_DIAGNOSTICS = {
    'parallel_literal_extent', 'f16_unary_negation', 'ordered_if_statement', 'ordered_index_not_proven',
}


def add_input_arguments(parser):
    parser.add_argument('--contract', help='JSON contract for a CUDA source and independent verification cases')
    parser.add_argument('--tilelang-root')


class RuntimeValidator:
    def __init__(self, contract_path, tilelang_root, nvcc, dsl_backend='cuda'):
        from .cases import describe_contract

        require(contract_path, '--contract is required', 'configuration_failure')
        self.contract = describe_contract(contract_path, tilelang_root)
        self.nvcc = nvcc
        self.dsl_backend = dsl_backend

    @classmethod
    def from_args(cls, args):
        return cls(args.contract, args.tilelang_root, args.nvcc, args.dsl_backend)

    def invoke(self, action, **arguments):
        env = {key: value for key, value in os.environ.items()
               if not any(word in key.upper() for word in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))
               and not key.startswith('OPENAI_')}
        env['PYTHONPATH'] = str(SOURCE_ROOT)
        completed = subprocess.run([sys.executable, '-B', '-m', 'intentlift.validation.worker'],
                                   input=json.dumps({'action': action, **arguments}),
                                   capture_output=True, text=True, env=env)
        try:
            result = json.loads(completed.stdout)
        except ValueError as exc:
            raise LiftError('validation_failure', 'runtime validator did not return JSON',
                            diagnostic=completed.stderr[-2000:]) from exc
        require(isinstance(result, dict) and type(result.get('ok')) is bool
                and completed.returncode == (0 if result['ok'] else 1),
                'runtime validator process/result status mismatch', 'validation_failure')
        return result

    def architecture(self):
        result = self.invoke('architecture')
        if not result['ok']:
            raise LiftError.from_record(result)
        return result['arch']

    def validate(self, dsl, work, *, generated=False):
        dsl = Path(dsl).resolve(strict=True)
        artifact_sha256 = hashlib.sha256(dsl.read_bytes()).hexdigest()
        result = self.invoke('validate', contract=self.contract, dsl=str(dsl), work=str(work),
                             nvcc=self.nvcc, dsl_backend=self.dsl_backend)
        if (generated and result.get('kind') == 'bench_unsupported'
                and result.get('diagnostic_code') in REPAIRABLE_OUTPUT_DIAGNOSTICS):
            result['kind'] = 'generated_program_invalid'
        if result['ok']:
            original = self.contract['validation']
            conditions = result.get('conditions', [])
            require(result.get('source_sha256') == self.contract['source_sha256']
                    and result.get('dsl_sha256') == artifact_sha256 == hashlib.sha256(dsl.read_bytes()).hexdigest()
                    and result.get('comparison') == original and result.get('dsl_backend') == self.dsl_backend
                    and [condition['condition'] for condition in conditions] == original['conditions']
                    and all(condition['passed'] is True for condition in conditions),
                    'validation does not bind the selected source, artifact and conditions', 'validation_failure')
        return result
