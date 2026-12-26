"""Require and record the same native PyTorch BLAS preference for both tables."""
import json
import os
from pathlib import Path
import runpy
import sys
import torch

folder, script, *args = sys.argv[1:]
assert os.environ.get('TORCH_BLAS_PREFER_CUBLASLT') == '1'
actual = str(torch.backends.cuda.preferred_blas_library())
assert actual == '_BlasBackend.Cublaslt', actual
record = dict(actual_blas=actual, TORCH_BLAS_PREFER_CUBLASLT=1,
              torch_version=torch.__version__, cuda_version=torch.version.cuda,
              script=script, args=args,
              scope='Native PyTorch cuBLASLt preference for both prefill and decode; '
                    'custom Triton/FlashAttention kernels retain their own implementations.')
path = Path(folder)/'blas.json'
path.write_text(json.dumps(record, indent=2)+'\n')
print('BLAS_CONFIG', json.dumps(record), flush=True)
sys.argv = [script, *args]
try:
    runpy.run_path(script, run_name='__main__')
finally:
    record['final_blas'] = str(torch.backends.cuda.preferred_blas_library())
    path.write_text(json.dumps(record, indent=2)+'\n')
assert record['final_blas'] == actual, record
