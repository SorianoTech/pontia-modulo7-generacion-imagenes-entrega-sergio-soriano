"""
Script para probar el modelo fine-tuneado y generar imágenes de prueba.

Uso:
    python test_model.py
"""

import logging
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    handlers=[
        logging.FileHandler("test_model.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------

PRETRAINED_MODEL_NAME = "CompVis/stable-diffusion-v1-4"
TRAINED_MODEL_DIR = Path("models_cache")
OUTPUT_DIR = Path("generated_images")

# Cambia automáticamente a CUDA si está disponible
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# En CPU usa float32. En CUDA puedes usar float16 para ahorrar VRAM.
TORCH_DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32

# Parámetros de generación
IMAGE_HEIGHT = 512
IMAGE_WIDTH = 512
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 7.5

# Prompts de prueba


TEST_PROMPTS = [
    "una ilustración de un libro antiguo, estilo victoriano",
    "grabado de una biblioteca antigua, detallado y hermoso",
    "ilustración vintage de un grimorio mágico con letras doradas",
    "dibujo en blanco y negro de una página de un libro antiguo",
    "ilustración de una escena de un cuento de hadas clásico",
    "grabado antiguo de una construcción arquitectónica, muy detallado",
]


# ---------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------

def validate_trained_model_dir(model_dir: Path) -> bool:
    """
    Valida que exista el directorio del modelo entrenado y sus componentes básicos.
    """
    required_subdirs = [
        "tokenizer",
        "text_encoder",
        "vae",
        "scheduler",
        "unet",
    ]

    if not model_dir.exists():
        logger.error("[ERROR] Directorio no encontrado: %s", model_dir)
        return False

    missing = []

    for subdir in required_subdirs:
        path = model_dir / subdir
        if not path.exists():
            missing.append(str(path))

    if missing:
        logger.error("[ERROR] Faltan componentes del modelo entrenado:")
        for item in missing:
            logger.error("  - %s", item)
        return False

    return True


def load_trained_components(model_dir: Path):
    """
    Carga los componentes del modelo fine-tuneado desde disco.

    Importante:
    - No cargamos safety_checker.
    - No cargamos feature_extractor.
    - Esto evita el problema de incompatibilidad con StableDiffusionSafetyChecker.
    """
    logger.info("Cargando componentes desde: %s", model_dir)

    logger.info("Cargando tokenizer...")
    tokenizer = CLIPTokenizer.from_pretrained(
        str(model_dir / "tokenizer")
    )
    logger.info("[OK] Tokenizer cargado")

    logger.info("Cargando text_encoder...")
    text_encoder = CLIPTextModel.from_pretrained(
        str(model_dir / "text_encoder"),
        torch_dtype=TORCH_DTYPE,
    ).to(DEVICE)
    logger.info("[OK] Text encoder cargado")

    logger.info("Cargando VAE...")
    vae = AutoencoderKL.from_pretrained(
        str(model_dir / "vae"),
        torch_dtype=TORCH_DTYPE,
    ).to(DEVICE)
    logger.info("[OK] VAE cargado")

    logger.info("Cargando scheduler...")
    scheduler = DDPMScheduler.from_pretrained(
        str(model_dir / "scheduler")
    )
    logger.info("[OK] Scheduler cargado")

    logger.info("Cargando UNet entrenado...")
    unet = UNet2DConditionModel.from_pretrained(
        str(model_dir / "unet"),
        torch_dtype=TORCH_DTYPE,
    ).to(DEVICE)
    logger.info("[OK] UNet cargado")

    return tokenizer, text_encoder, vae, scheduler, unet


def build_pipeline(
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    vae: AutoencoderKL,
    scheduler: DDPMScheduler,
    unet: UNet2DConditionModel,
) -> StableDiffusionPipeline:
    """
    Construye el pipeline de Stable Diffusion sin Safety Checker.

    Esta es la parte que soluciona el problema:

        safety_checker=None
        requires_safety_checker=False

    Además, no pasamos feature_extractor porque sin safety_checker no hace falta.
    """
    logger.info("Construyendo pipeline sin Safety Checker...")

    pipeline = StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to(DEVICE)

    if DEVICE.type == "cuda":
        logger.info("CUDA detectado. Activando optimizaciones para GPU.")

        # Reduce consumo de memoria en algunos escenarios
        pipeline.enable_attention_slicing()

        # Opcional: mejora rendimiento si la versión instalada lo soporta
        try:
            pipeline.enable_xformers_memory_efficient_attention()
            logger.info("[OK] xformers memory efficient attention activado")
        except Exception as exc:
            logger.warning(
                "[WARN] No se pudo activar xformers. Se continúa sin ello. Detalle: %s",
                exc,
            )
    else:
        logger.info("Ejecutando en CPU. Esto puede tardar bastante.")
        # En CPU no suele aportar beneficio activar attention slicing.
        pipeline.disable_attention_slicing()

    logger.info("[OK] Pipeline construido correctamente")
    return pipeline


def generate_test_images(pipeline: StableDiffusionPipeline) -> None:
    """
    Genera imágenes usando los prompts definidos en TEST_PROMPTS.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Generando imágenes de prueba")
    logger.info("=" * 60)

    for idx, prompt in enumerate(TEST_PROMPTS, start=1):
        logger.info("[%s/%s] Generando imagen para prompt: %s", idx, len(TEST_PROMPTS), prompt)

        try:
            generator = torch.Generator(device=DEVICE).manual_seed(42 + idx)

            with torch.inference_mode():
                result = pipeline(
                    prompt=prompt,
                    height=IMAGE_HEIGHT,
                    width=IMAGE_WIDTH,
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    generator=generator,
                )

            image = result.images[0]

            output_file = OUTPUT_DIR / f"pre_train_test_{idx:02d}.png"
            image.save(output_file)

            logger.info("[OK] Imagen guardada: %s", output_file)

        except Exception as exc:
            logger.exception("[ERROR] Error generando imagen %s: %s", idx, exc)
            continue


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def test_model() -> None:
    """
    Prueba el modelo entrenado y genera imágenes.
    """
    try:
        logger.info("=" * 60)
        logger.info("Iniciando prueba del modelo fine-tuneado")
        logger.info("Dispositivo: %s", DEVICE)
        logger.info("Torch dtype: %s", TORCH_DTYPE)
        logger.info("=" * 60)

        if not validate_trained_model_dir(TRAINED_MODEL_DIR):
            logger.error("No se puede continuar porque faltan componentes del modelo.")
            return

        tokenizer, text_encoder, vae, scheduler, unet = load_trained_components(
            TRAINED_MODEL_DIR
        )

        pipeline = build_pipeline(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            scheduler=scheduler,
            unet=unet,
        )

        generate_test_images(pipeline)

        logger.info("=" * 60)
        logger.info("[OK] PRUEBA COMPLETADA EXITOSAMENTE")
        logger.info("Imágenes guardadas en: %s", OUTPUT_DIR)
        logger.info("=" * 60)

    except KeyboardInterrupt:
        logger.warning("[WARN] Prueba interrumpida por el usuario")

    except Exception as exc:
        logger.exception("[ERROR] Error no manejado: %s", exc)


if __name__ == "__main__":
    test_model()