## Resumen

Este proyecto permite realizar un fine-tuning de Stable Diffusion v1.Ejecutándose únicamente en CPU, con soporte para recuperación ante fallos, checkpoints automáticos y caché local de modelos y datasets.

Repositorio de huggingface original: [https://huggingface.co/datasets/gigant/oldbookillustrations](https://huggingface.co/datasets/gigant/oldbookillustrations)

Repositorio huggingface finetuning: [https://huggingface.co/SorianoTech/pontia-generador-imagenes-vintage](https://huggingface.co/SorianoTech/pontia-generador-imagenes-vintage)


### Requisitos

* Python 3.8 o superior.
* Aproximadamente 50 GB de espacio libre en disco.
* Conexión a Internet en la primera ejecución para descargar modelos y datasets.
* GPU opcional.

### Instalación

```bash
pip install -r requirements.txt
```

### Ejecución

```bash
python finetune_stable_diffusion_cpu.py
```

El proceso realiza automáticamente:

* Descarga del modelo Stable Diffusion v1.4 (solo la primera vez).
* Descarga y preparación del dataset.
* Entrenamiento durante 2 épocas.
* Guardado del modelo entrenado en `trained_model/`.

### Estructura del proyecto

```text
stablediffusion/
├── finetune_stable_diffusion_cpu.py
├── requirements.txt
├── README.md
├── trained_model/
├── checkpoints/
├── data/
├── models_cache/
├──training.log
├── upload_model.py
├── test_model.py
```

### Sistema de caché

El proyecto almacena localmente:

* Modelos descargados desde Hugging Face.
* Dataset utilizado para el entrenamiento.
* Checkpoints generados durante las épocas.

Tras la primera ejecución, el proyecto puede funcionar sin conexión a Internet.

Ventajas:

* Reducción significativa de tiempos de carga.
* Funcionamiento offline.
* Menor consumo de ancho de banda.
* Posibilidad de mover el proyecto completo a otra máquina conservando la caché.


### Recuperación ante fallos

El script está preparado para continuar en distintos escenarios:

* Fallos al descargar modelos.
* Problemas descargando el dataset.
* Errores durante algunos batches del entrenamiento.
* Fallos puntuales en una época completa.
* Errores al guardar el modelo final.

Los checkpoints se guardan al finalizar cada época, permitiendo reanudar el trabajo sin empezar desde cero.

### Monitorización

Toda la actividad se registra en:

```text
training.log
```

Permite revisar:

* Descarga de modelos.
* Carga de datasets.
* Inicio y fin de cada época.
* Valor medio de pérdida (loss).
* Checkpoints generados.
* Errores y excepciones.

### Tiempos aproximados

Primera ejecución:

* Descarga de modelos: 5-10 minutos.
* Descarga de dataset: 2-5 minutos.
* Entrenamiento por época: 30-60 minutos.

### Parámetros configurables

Dentro del script pueden modificarse:

```python
BATCH_SIZE = 6
NUM_EPOCHS = 2
LEARNING_RATE = 1e-5
MAX_TRAIN_SAMPLES = 200
```

### Probar el modelo entrenado:

```bash
python test_model.py
```

### Problemas habituales

* Falta de espacio en disco.
* Dependencias no instaladas.
* Conexión a Internet inestable en la primera ejecución.
* Rendimiento lento al entrenar únicamente con CPU.

### Observaciones

* Los checkpoints se generan automáticamente.
* El entrenamiento puede reanudarse tras un fallo.
* El registro de actividad queda almacenado en `training.log`.
* Después de la primera descarga, el proyecto puede funcionar completamente offline.
