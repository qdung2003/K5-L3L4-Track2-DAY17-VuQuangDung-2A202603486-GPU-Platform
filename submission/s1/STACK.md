# S1 · Stack từ phần cứng đến framework

Nguồn: [`results/env.json`](../../results/env.json) (lệnh `python run.py check env`) và `nvidia-smi` trên Colab, ngày 01/12/2026.

## Chuỗi stack của máy đã đo

```
  PyTorch 2.14.1+cu130            framework: autograd, nn, autocast; gọi kernel qua các thư viện bên dưới
        │  mang theo trong wheel:
  CUDA runtime 13.0 · cuDNN 9.28.0 (92800) · cuBLAS
        │                         thư viện user-space: kernel conv/matmul đã biên dịch sẵn cho từng kiến trúc (sm_xx)
  NVIDIA driver 580.82.07          kernel-mode driver; `nvidia-smi` báo hỗ trợ CUDA tối đa 13.0
        │
  Tesla T4 · Turing · compute capability 7.5 (sm_75) · 15360 MiB · có tensor core fp16
        │
  Host: Colab VM, Linux 6.6, Python 3.13.16, 2 vCPU
```

Mỗi tầng chỉ chạy được khi tầng dưới đủ mới: runtime 13.0 cần driver hỗ trợ ≥ 13.0, còn kernel trong wheel phải có bản cho sm_75 (hoặc PTX đủ cũ để JIT lên sm_75).

## 1. Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ: cài `torch …+cu130` trên một máy có driver chỉ hỗ trợ tối đa CUDA 12.4.

- `torch.cuda.is_available()` trả `False`, kèm cảnh báo *"The NVIDIA driver on your system is too old (found version 12040)…"*. Nếu ép dùng GPU sẽ gặp lỗi `CUDA driver version is insufficient for CUDA runtime version` (`cudaErrorInsufficientDriver`).
- **Tầng lỗi:** ranh giới giữa **CUDA runtime** (nằm trong wheel) và **driver** (cài trên host). Code và GPU không có lỗi gì; driver quá cũ nên không hiểu runtime mới.
- **Cách sửa:** nâng driver, hoặc cài wheel build cho CUDA cũ hơn (ví dụ `cu124`). Tương thích "minor version" chỉ giúp trong cùng một major (12.x với 12.x), không áp dụng từ 13.x xuống driver đời 12.

## 2. Image chỉ build cho `sm_90` chạy trên T4 (`sm_75`)

- Nếu image chỉ chứa mã máy (SASS) cho sm_90, PyTorch sẽ cảnh báo lúc khởi tạo: *"Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation… supports sm_90"*. Đến kernel đầu tiên thì lỗi `CUDA error: no kernel image is available for execution on the device`.
- Có PTX `compute_90` cũng không cứu được, vì PTX chỉ JIT được **lên** kiến trúc mới hơn, không JIT **xuống** sm_75.
- **Tầng lỗi:** tầng **framework/thư viện**, cụ thể là bản biên dịch kernel (fatbinary) trong image. Driver và runtime vẫn có thể hợp lệ.
- **Cách sửa:** build lại với `TORCH_CUDA_ARCH_LIST="7.5;9.0"` (hoặc kèm PTX cho kiến trúc thấp nhất cần chạy), hoặc dùng wheel chính thức đã có sẵn sm_75.
