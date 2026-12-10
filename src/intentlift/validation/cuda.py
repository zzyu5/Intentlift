"""Compile original CUDA independently and execute via CUDA Driver API."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
from ..core.cuda_input import cubin_command
from .errors import require


def check(result, operation):
    require(int(result[0]) == 0, f"CUDA Driver {operation} failed: {result[0]}", "environment_failure")
    return result[1:]


class CudaProgram:
    def __init__(self, contract, nvcc, work, name='original'):
        import torch
        from cuda.bindings import driver
        self.driver = driver
        self.contract = contract
        require(torch.cuda.is_available(), "CUDA GPU unavailable", "environment_failure")
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}"
        self.arch = arch
        require(hashlib.sha256(Path(contract['source']).read_bytes()).hexdigest() == contract['source_sha256'],
                "original CUDA changed after contract creation")
        image = Path(work) / (name + '.cubin')
        command = cubin_command(nvcc, arch, contract, image)
        try:
            compiled = subprocess.run(command, capture_output=True, text=True)
        except OSError as exc:
            raise RuntimeError('CUDA toolchain unavailable') from exc
        (Path(work) / (name + '_cuda_compile.log')).write_text(compiled.stdout + compiled.stderr)
        require(compiled.returncode == 0 and image.is_file(),
                f'{name} CUDA compilation failed: ' + compiled.stderr[-1200:], 'environment_failure')
        torch.cuda.set_device(torch.cuda.current_device())
        torch.empty((), device='cuda')
        check(driver.cuInit(0), 'cuInit')
        self.image = image.read_bytes()
        self.module, = check(driver.cuModuleLoadData(self.image), 'cuModuleLoadData')
        self.function, = check(driver.cuModuleGetFunction(self.module, contract['entry'].encode()), 'cuModuleGetFunction')

    def run(self, arguments):
        import torch
        pointers = tuple(ctypes.c_void_p(a.data_ptr()) for a in arguments)
        types = tuple(ctypes.c_void_p for _ in arguments)
        check(self.driver.cuLaunchKernel(self.function, *self.contract['grid'], *self.contract['block'],
                                        self.contract['shared_mem'], 0, (pointers, types), 0), 'cuLaunchKernel')
        torch.cuda.synchronize()

    def close(self):
        if getattr(self, 'module', None) is not None:
            check(self.driver.cuModuleUnload(self.module), 'cuModuleUnload')
            self.module = None
