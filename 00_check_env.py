"""Módulo 0. Comprueba el entorno de la demo con python 00_check_env.py."""
import platform
from importlib.metadata import PackageNotFoundError, version

import torch

from common import load_config


def print_versions() -> None:
    print(f"Python: {platform.python_version()}")
    for package in ("torch", "transformers", "vllm", "lm-eval", "datasets", "huggingface-hub", "pandas"):
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError:
            print(f"{package}: no instalado")
    print(f"CUDA de PyTorch: {torch.version.cuda}")


def main() -> None:
    cfg = load_config()
    print_versions()

    # La precisión se fija en config.yaml para repetir el experimento en otra máquina.
    dtype = cfg["dtype"]
    print(f"dtype configurado: {dtype}")
    if dtype not in ("float16", "bfloat16", "float32"):
        raise ValueError("En config.yaml usa float16, bfloat16 o float32.")

    if not torch.cuda.is_available():
        print("Sin CUDA. Para probar Transformers en CPU usa float32. La demo de vLLM requiere GPU.")
        return

    # Mostramos todas las GPU visibles. La demo usa la primera.
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"Compute capability: {torch.cuda.get_device_capability(i)}")
        free, total = torch.cuda.mem_get_info(i)
        print(f"VRAM libre: {free / 2**30:.2f} de {total / 2**30:.2f} GiB")

    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    print(f"BF16 nativo en GPU 0: {bf16}")
    if dtype == "bfloat16" and not bf16:
        print("La GPU 0 no admite bfloat16 nativo. Usa float16 en config.yaml.")

    # vLLM calcula su presupuesto sobre la memoria total, no sobre la libre.
    free, total = torch.cuda.mem_get_info(0)
    fraction = cfg["vllm"]["gpu_memory_utilization"]
    print(f"VRAM solicitada por vLLM: {fraction:.0%} de la GPU 0")
    if fraction * total > free:
        print("Falta VRAM libre. Reduce gpu_memory_utilization en config.yaml.")


if __name__ == "__main__":
    main()
