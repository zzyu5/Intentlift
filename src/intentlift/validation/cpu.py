"""Compile the checked scalar IntentDSL subset to a native host function."""
import ctypes
from pathlib import Path
import shutil
import subprocess

from .dsl import lower
from .errors import require


HOST_MATH = """\
#include <stdint.h>
#include <math.h>
using __half = _Float16;
constexpr float CUDART_INF_F = INFINITY;
static inline float __half2float(__half x) { return static_cast<float>(x); }
static inline __half __float2half_rn(float x) { return static_cast<__half>(x); }
static inline __half __hadd(__half a, __half b) { return static_cast<__half>(a + b); }
static inline __half __hmul(__half a, __half b) { return static_cast<__half>(a * b); }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
static inline int __float2int_rz(float x) {
    return x >= -0x1p31f && x < 0x1p31f ? static_cast<int>(x) : INT32_MIN;
}
"""


class CpuProgram:
    def __init__(self, source, contract, work):
        program = lower(source, contract, cpu=True)
        compiler = shutil.which('clang++')
        require(compiler, 'native CPU backend requires clang++ with _Float16 support', 'environment_failure')
        path = Path(work) / 'dsl_cpu.cpp'
        library = path.with_suffix('.so')
        path.write_text(HOST_MATH + program)
        completed = subprocess.run([compiler, '-shared', '-fPIC', '-O2', '-std=c++17',
                                    '-ffp-contract=off', '-fno-fast-math', str(path), '-o', str(library)],
                                   capture_output=True, text=True)
        require(completed.returncode == 0 and library.is_file(),
                'native CPU compilation failed: ' + completed.stderr[-1500:], 'environment_failure')
        self.library = ctypes.CDLL(str(library))
        self.execute = self.library.execute
        self.execute.argtypes = [ctypes.c_void_p] * len(contract['parameters'])
        self.execute.restype = None

    def run(self, arguments):
        self.execute(*(tensor.data_ptr() for tensor in arguments))

    def close(self):
        self.execute = None
        self.library = None
