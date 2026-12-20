# llm-tools-demo

Demo introductoria (~20 min) de herramientas para diseñar, ejecutar, guardar y evaluar
experimentos con LLMs: PyTorch, transformers, vLLM, pandas y LM Eval Harness.
Caso de estudio: *Optimal Self-Consistency for Efficient Reasoning with LLMs* (arXiv 2511.12309,
PDF en este repo). Del paper se toma solo su patrón de trabajo: **generar una vez, guardar todo
y analizar muchas veces**.

Para seguir la presentación o recorrer el código paso a paso, abre el [guion de la demo](DEMO.md).

El plan completo (bloques de la demo, mapa de herramientas, módulos) está en
[demo_herramientas_llms.md](demo_herramientas_llms.md).

## Requisitos

- Linux con GPU NVIDIA. En Windows, usar **WSL2 (Ubuntu)**: vLLM no corre en Windows nativo.
- **Driver NVIDIA instalado en Windows**, no dentro de WSL. WSL usa el driver de Windows;
  `nvidia-smi` dentro de WSL debe mostrar la GPU.
- ~10 GB de disco para el entorno (`.venv/`) y espacio adicional para los archivos temporales,
  la caché de pip y los modelos de Hugging Face.
- Python 3.12 con el módulo `venv` y soporte para instalar `pip`.

Probado en: RTX 2060 6 GB (Turing, CC 7.5), WSL2 con Ubuntu 26.04, driver 591.74.

### Memoria en WSL (opcional)

WSL usa por defecto la mitad de la RAM de Windows. Si vLLM se queda sin RAM al cargar el modelo,
crear `C:\Users\<usuario>\.wslconfig` con, por ejemplo:

```ini
[wsl2]
memory=12GB
swap=8GB
```

y reiniciar WSL desde PowerShell con `wsl --shutdown`.

## Instalación

```bash
git clone https://github.com/DanteArenas/llm-tools-demo.git
cd llm-tools-demo
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

La primera instalación puede tardar varios minutos por el tamaño de PyTorch y CUDA.
Si `/tmp` tiene poco espacio, usa el disco del proyecto para las descargas temporales.
En el paso de instalación, ejecuta `TMPDIR="$PWD/.venv" python -m pip install -r requirements.txt`.

En cada terminal nueva, desde la raíz del proyecto, activa el entorno antes de ejecutar los scripts.

```bash
source .venv/bin/activate
python -c "import torch; print(torch.cuda.is_available())"
python 00_check_env.py
```

La consulta de PyTorch debería imprimir `True` si detecta la GPU. Para salir del entorno usa `deactivate`.

## Entorno y versiones

[requirements.txt](requirements.txt) fija las versiones de las dependencias directas.
Al instalar, pip resuelve las versiones de las dependencias transitivas, que pueden variar
entre instalaciones. Al actualizar vLLM, revisa también las versiones compatibles de
torch y transformers. Después vuelve a instalar con `python -m pip install -r requirements.txt`
y comprueba el entorno con `python -m pip check`.

| Paquete | Versión | Nota |
| --- | --- | --- |
| Python | 3.12 | |
| vllm | 0.33.0 | |
| torch | 2.14.0 (CUDA 13.0) | la fija vllm |
| transformers | 5.20.2 | vllm 0.33.0 exige `>=5.16.1,<5.21` |
| lm-eval | 0.4.13 | extras `[hf,vllm]` (incluye accelerate) |
| datasets / huggingface-hub | 5.2.0 / 2.4.0 | |
| pandas / pyarrow / pyyaml | 3.1.1 / 26.0.1 / 6.0.3 | |

### Notas para GPUs sin bfloat16 (Turing y anteriores, CC < 8.0)

- En `config.yaml` fijamos `dtype: float16` para la RTX 2060. Usa `dtype=cfg["dtype"]` tanto en Transformers como en vLLM. El módulo 0 comprueba la compatibilidad sin cambiar la configuración.
- FlashAttention y FlashInfer requieren CC ≥ 8.0: vLLM cae a backends de atención más lentos
  (Triton / FlexAttention). Para la escala de la demo no importa.
- Con 6 GB y el escritorio de Windows ocupando ~1 GB, usar en vLLM `gpu_memory_utilization` ≈ 0.70,
  `max_model_len` ≈ 2048 y `enforce_eager: true` (ver `config.yaml`).

## Estructura

```
llm-tools-demo/
├── config.yaml              # configuración única: modelo, dtype, nº preguntas, n, temperatura, semilla
├── requirements.txt         # dependencias directas para Python 3.12
├── common.py                # utilidades compartidas: leer la configuración y extraer respuestas
├── 00_check_env.py          # Módulo 0
├── 01_hub_and_data.py       # Módulo 1
├── 02a_transformers_basic.py # Módulo 2a: ejemplo básico (3 prompts fijos)
├── 02b_transformers_infer.py # Módulo 2b: GSM8K + tokens/s
├── 03a_vllm_basic.py         # Módulo 3a: ejemplo básico (mismos 3 prompts)
├── 03b_vllm_infer.py         # Módulo 3b: GSM8K, 5 muestras + tokens/s
├── 04_save_outputs.py       # Módulo 4
├── 05_lm_eval.sh            # Módulo 5
├── tasks/                   # YAML de la tarea propia de LM Eval Harness
├── outputs/                 # generaciones y metadatos (ignorado por git)
└── demo_herramientas_llms.md
```

## Módulos

| Módulo | Archivo | Qué hace | Estado |
| --- | --- | --- | --- |
| 0. Entorno | `00_check_env.py` | GPUs, VRAM libre, `dtype` y versiones | implementado |
| 1. Hub y datos | `01_hub_and_data.py` | Modelo en caché, GSM8K y prompts con chat template | pendiente |
| 2a. transformers básico | `02a_transformers_basic.py` | 3 prompts fijos con chat template | pendiente |
| 2b. Inferencia con transformers | `02b_transformers_infer.py` | 1 respuesta por pregunta de GSM8K y tokens/s | pendiente |
| 3a. vLLM básico | `03a_vllm_basic.py` | Comprobar la VRAM y generar con los mismos 3 prompts que 2a | VRAM implementada, generación pendiente |
| 3b. Inferencia con vLLM | `03b_vllm_infer.py` | 5 respuestas por pregunta de GSM8K y tokens/s | pendiente |
| 4. Guardar y analizar | `04_save_outputs.py` | Parquet + metadatos; accuracy y maj@k | pendiente |
| 5. LM Eval Harness | `05_lm_eval.sh`, `tasks/` | gsm8k con backends hf y vllm; maj@k | pendiente |
