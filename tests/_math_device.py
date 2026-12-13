"""Use the CUDA math path when visible. CUDA_VISIBLE_DEVICES=-1 selects CPU for CI."""
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Check Dynamo capture and autograd without depending on a C++ compiler on CPU.
# Retain the default Inductor path in the CUDA suite.
COMPILE_OPTIONS = {} if DEVICE.type == "cuda" else {"backend": "aot_eager"}
