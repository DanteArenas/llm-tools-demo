"""Módulo 3a: ejemplo básico de generación con vLLM.

Se espera: ~15 líneas legibles en pantalla. Los mismos 3 prompts de 02a con LLM + SamplingParams
(seed fija) y llm.chat() para aplicar el chat template; imprimir prompt y respuesta.
Límites de memoria para 6 GB (gpu_memory_utilization ~0.70, max_model_len ~2048,
enforce_eager=True), sin max_num_seqs=1 para no desactivar el batching. Sin GSM8K ni guardado.
"""
import torch

from common import load_config


def main() -> None:
    if not torch.cuda.is_available():
        print("La demo de vLLM requiere una GPU con CUDA.")
        return

    cfg = load_config()
    # vLLM calcula su presupuesto sobre la memoria total, no sobre la libre.
    free, total = torch.cuda.mem_get_info(0)
    fraction = cfg["vllm"]["gpu_memory_utilization"]
    print(f"VRAM solicitada por vLLM: {fraction:.0%} de la GPU 0")
    if fraction * total > free:
        print("Falta VRAM libre. Reduce gpu_memory_utilization en config.yaml.")


if __name__ == "__main__":
    main()
