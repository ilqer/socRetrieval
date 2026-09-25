"""Exit non-zero unless torch is a CUDA build that sees the GPU and can run on it."""

import sys

import torch

print("torch", torch.__version__, "cuda build", torch.version.cuda)
if not torch.version.cuda or not torch.cuda.is_available():
    print("NO CUDA: the dense and rerank arms would run on the CPU")
    sys.exit(3)
x = torch.randn(2048, 2048, device="cuda")
torch.cuda.synchronize()
print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print("matmul ok", float((x @ x).abs().sum()) > 0)

from sentence_transformers import SentenceTransformer  # noqa: E402

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
print("sentence-transformers device", model.device)
sys.exit(0 if model.device.type == "cuda" else 4)
