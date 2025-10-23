import torch
# 检查CUDA是否对PyTorch可用
print("CUDA available:", torch.cuda.is_available())
# 打印PyTorch构建时使用的CUDA版本
print("PyTorch CUDA version:", torch.version.cuda)
# 如果可用，打印GPU设备名称
if torch.cuda.is_available():
    print("GPU device:", torch.cuda.get_device_name(0))