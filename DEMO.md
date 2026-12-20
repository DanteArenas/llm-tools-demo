# De una pregunta a un experimento con LLMs

**Guion de 20 minutos y guía de lectura del repositorio.** Las preguntas en
cursiva abren cada bloque. Los enlaces llevan al código que conviene mostrar en pantalla.

**Qué puedes ejecutar hoy.** El módulo 0 está listo. El 3a ya comprueba la memoria
para vLLM. El resto del recorrido describe la demo prevista y se irá completando
junto con los scripts.

| Minuto | Bloque | Qué mostrar |
| --- | --- | --- |
| 00–02 | [Introducción](#introducción) | La pregunta del experimento |
| 02–04 | [0 · Entorno](#0-entorno) | GPU, memoria y precisión |
| 04–07 | [1 · Modelos y datos](#1-modelos-y-datos) | Una pregunta de GSM8K en formato de chat |
| 07–10 | [2 · Transformers](#2-transformers) | Una respuesta por pregunta |
| 10–14 | [3 · vLLM](#3-vllm) | Cinco respuestas por pregunta |
| 14–17 | [4 · Guardar y analizar](#4-guardar-y-analizar) | Votación sobre las respuestas guardadas |
| 17–19 | [5 · Evaluación](#5-evaluación) | Una tarea de LM Eval Harness |
| 19–20 | [Cierre](#cierre) | Qué herramienta usar en cada etapa |

## Antes de presentar

Sigue la [instalación del README](README.md#instalación). Desde la raíz del
repositorio, activa el entorno y abre [config.yaml](config.yaml) en el editor.

```bash
source .venv/bin/activate
```

Para la demo completa, descarga el modelo y los datos con antelación. Ten a mano
una ejecución guardada para poder explicar los resultados sin esperar a la GPU.

## Introducción

*Si le hacemos cinco veces la misma pregunta a un modelo, ¿acertará más a menudo
si elegimos la respuesta que más se repite?*

Imagina que la respuesta correcta es 12 y el modelo devuelve estas cinco respuestas.

| Intento | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Respuesta | 10 | 12 | 12 | 8 | 12 |

Con el primer intento fallamos. Al votar entre los cinco, gana 12. Es un ejemplo
inventado para explicar la votación. ¿Pasará lo mismo al repetirlo con más preguntas?

El [artículo de referencia](2511.12309v2.pdf) estudia la autoconsistencia con
distintos presupuestos de generación. Seguiremos su estrategia de
**generar una vez, guardar todas las respuestas y analizarlas varias veces**.

Abre [config.yaml](config.yaml) y señala tres parámetros.

```yaml
model: Qwen/Qwen2.5-1.5B-Instruct
num_questions: 10
n_samples: 5
```

Queremos obtener 50 respuestas para comparar qué pasa al usar una, tres o cinco
por pregunta. Diez preguntas bastan para mostrar el método. Harían falta más
datos para sacar conclusiones sobre el modelo.

> Antes de descargar los pesos, ¿qué recursos tenemos para ejecutar el modelo?

## 0. Entorno

*Acabamos de entrar al servidor del departamento. ¿Qué GPU tenemos disponible?*

### Paso 1. Mirar la máquina

```bash
nvidia-smi
```

Localiza el nombre de la GPU, la columna `Memory-Usage` y la columna `GPU-Util`.
Si el servidor es compartido, revisa también la tabla de procesos.

**Pregunta al público.** ¿Puede una GPU tener casi toda la memoria ocupada y
estar al 0 % de utilización? Sí. Los pesos pueden seguir en memoria mientras el
modelo espera la siguiente petición.

### Paso 2. Comprobar qué ve Python

```bash
python 00_check_env.py
```

Abre [00_check_env.py](00_check_env.py). Empieza por `print_versions()` y sigue
con `main()`. Para ver cómo se lee el YAML, abre [load_config() en common.py](common.py).

| En el código | Qué mirar en la salida |
| --- | --- |
| `version(package)` | Versión instalada de cada biblioteca |
| `torch.cuda.is_available()` | Si PyTorch puede usar CUDA desde este entorno |
| `torch.cuda.device_count()` | Cuántas GPU ve el proceso |
| `torch.cuda.get_device_capability(i)` | Capacidad de cómputo de cada GPU |
| `torch.cuda.mem_get_info(i)` | Memoria libre y total, en ese orden |
| `torch.cuda.is_bf16_supported(including_emulation=False)` | Soporte nativo de BF16 en la GPU actual |

### Paso 3. Interpretar la salida

Ejemplo de una ejecución en la RTX 2060 del proyecto. La memoria libre cambia
según los procesos activos.

```text
dtype configurado: float16
GPU 0: NVIDIA GeForce RTX 2060
Compute capability: (7, 5)
VRAM libre: 4.99 de 6.00 GiB
BF16 nativo en GPU 0: False
```

Vuelve a `dtype: float16` en [config.yaml](config.yaml). Con unos 1.500 millones
de parámetros a dos bytes cada uno, solo los pesos ocupan aproximadamente
2,8 GiB. También necesitaremos memoria durante la generación. La RTX 2060
carece de soporte nativo para BF16, así que elegimos FP16 explícitamente.

**Idea clave.** El script muestra los recursos disponibles y avisa de posibles
incompatibilidades. La precisión del experimento queda fijada en el YAML.

> Ya sabemos con qué máquina contamos. ¿Cómo preparamos la primera pregunta?

## 1. Modelos y datos

*¿Qué recibe realmente el modelo cuando le hacemos una pregunta?*

**Mostrar en [01_hub_and_data.py](01_hub_and_data.py)**

1. Localizar la descarga de Qwen en la caché de Hugging Face con `snapshot_download()`.
2. Cargar GSM8K con `load_dataset("openai/gsm8k", "main")` e inspeccionar un ejemplo.
3. Separar la respuesta correcta que aparece después de `####` y reservarla para evaluar.
4. Comparar la pregunta original con el texto que produce `apply_chat_template()`.

**Qué observar.** El formato de chat marca quién pregunta y dónde empieza a
responder el asistente. La respuesta correcta queda fuera del prompt.

> Con el prompt preparado, ¿cómo obtenemos la primera respuesta?

## 2. Transformers

*¿Cómo pasamos de una pregunta a texto generado?*

- **[2a · Ejemplo básico](02a_transformers_basic.py).** Mostrar tres prompts fijos
  y seguir uno desde `pipeline("text-generation")` hasta la respuesta.
- **[2b · GSM8K](02b_transformers_infer.py).** Comparar la API de alto nivel con
  `model.generate()`. Generar una respuesta por pregunta y medir tokens por segundo.

**Qué observar.** Identificar dónde termina el prompt y empieza el texto nuevo.
Para medir la velocidad de generación, contar solo los tokens nuevos.

> Ahora queremos cinco intentos por pregunta. ¿Cómo los pedimos en lote?

## 3. vLLM

*¿Cómo generamos varias respuestas sin lanzar el script cinco veces?*

**Disponible hoy.** Ejecuta la comprobación de memoria de [3a](03a_vllm_basic.py).

```bash
python 03a_vllm_basic.py
```

Señala `gpu_memory_utilization: 0.70` en el YAML. En una GPU de 6 GiB, vLLM
tiene un presupuesto de 4,2 GiB. Compara esa cifra con la memoria libre del
módulo 0. Que alcance para ese presupuesto aún no garantiza que el modelo quepa.

**Generación pendiente.** Comparar los mismos tres prompts de 2a con `llm.chat()`.
Después, en [3b](03b_vllm_infer.py), mostrar cómo `SamplingParams(n=5)` produce
cinco muestras por cada una de las diez preguntas.

**Qué observar.** Contar las 50 respuestas y revisar los tokens por segundo.
Para comparar la velocidad de ambos motores en igualdad de condiciones,
usar el mismo número de muestras y los mismos límites de generación.

> Ya pagamos el coste de generar 50 respuestas. ¿Cómo aprovechamos todas las muestras?

## 4. Guardar y analizar

*¿Podemos cambiar el número de votos sin volver a ejecutar el modelo?*

**Mostrar en [04_save_outputs.py](04_save_outputs.py)**

- Guardar en `outputs/generations.parquet` una fila por muestra, con la pregunta,
  el texto generado, la respuesta extraída y la respuesta correcta.
- Registrar en `outputs/run_meta.json` la configuración, la semilla, el prompt,
  la revisión del modelo y las versiones de las bibliotecas.
- Volver a leer el archivo con pandas y agrupar las respuestas por pregunta.

**Qué observar.** Retomar el ejemplo de la introducción. Con los tres primeros
intentos (10, 12, 12) ya gana 12. Al repetir la votación en todas las preguntas,
`maj@k` indica la proporción de aciertos al votar entre las primeras *k* muestras.
Para comparar resultados, documentar cómo se resuelven los empates.

> ¿Cómo repetimos la evaluación con una tarea que otros investigadores puedan ejecutar?

## 5. Evaluación

*¿Qué hay que mantener fijo para comparar dos ejecuciones?*

**Mostrar** [05_lm_eval.sh](05_lm_eval.sh) y la [tarea personalizada](tasks/README.md).
Identificar la tarea GSM8K, el motor de inferencia y el límite de ejemplos.
Abrir una muestra registrada por LM Eval Harness y seguir el recorrido desde el
prompt hasta la respuesta que se puntúa.

**Qué observar.** Antes de comparar porcentajes, comprobar que ambas ejecuciones
usan las mismas preguntas, el mismo formato de prompt y la misma regla de
extracción. El módulo 4 reutiliza las generaciones guardadas. Ejecutar el
harness con un modelo puede generar respuestas nuevas.

## Cierre

*Si mañana queremos probar otra estrategia de votación, ¿qué parte repetimos?*

Si las muestras guardadas alcanzan, basta con volver al módulo 4.
Para probar otro modelo habrá que generar respuestas nuevas.

| Necesito… | Empezaría por… |
| --- | --- |
| Revisar la máquina | NVIDIA-SMI y PyTorch |
| Conseguir el modelo y los datos | Hugging Face Hub y Datasets |
| Entender una generación | Transformers |
| Generar en lote | vLLM |
| Analizar las respuestas guardadas | pandas y Parquet |
| Ejecutar una evaluación estándar | LM Eval Harness |
