import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, cast

import torch
from datasets import load_dataset
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel  # type: ignore
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

# Configurar logging con UTF-8 para evitar errores de codificación en Windows
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


PRETRAINED_MODEL_NAME = "CompVis/stable-diffusion-v1-4"
DATASET_NAME = "gigant/oldbookillustrations"
OUTPUT_DIR = "trained_model"
CHECKPOINT_DIR = "checkpoints"
DATA_DIR = "data"  # Caché local del dataset
MODELS_CACHE_DIR = "models_cache"  # Caché local de modelos pre-entrenados
IMAGE_SIZE = 256
BATCH_SIZE = 6
NUM_EPOCHS = 2
LEARNING_RATE = 1e-5
MAX_TRAIN_SAMPLES = 200


def square_crop_and_resize(image: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    """Crops the image to a square and resizes it to a fixed size."""
    try:
        image = image.convert("RGB")
        width, height = image.size
        min_dim = min(width, height)
        left = (width - min_dim) // 2
        top = (height - min_dim) // 2
        right = left + min_dim
        bottom = top + min_dim
        image = image.crop((left, top, right, bottom))
        
        # Manejo de compatibilidad entre versiones de Pillow
        try:
            resample = Image.Resampling.BILINEAR  # Pillow >= 10.0.0
        except (AttributeError, TypeError):
            resample = Image.BILINEAR  # type: ignore  # Pillow < 10.0.0
        
        return image.resize((size, size), resample=resample)
    except Exception as e:
        logger.error(f"Error procesando imagen: {e}")
        raise


class OldBookIllustrationsDataset(Dataset):
    def __init__(self, dataset: Any, tokenizer: CLIPTokenizer):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.image_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        try:
            example = self.dataset[idx]
            image = square_crop_and_resize(example["1600px"])
            caption = example.get("info_alt") or "an illustration"

            tokenized = self.tokenizer(
                caption,
                padding="max_length",
                truncation=True,
                max_length=self.tokenizer.model_max_length,
                return_tensors="pt",
            )

            pixel_values = self.image_transform(image)
            return {
                "pixel_values": pixel_values,
                "input_ids": tokenized.input_ids.squeeze(0),
                "attention_mask": tokenized.attention_mask.squeeze(0),
            }
        except Exception as e:
            logger.error(f"Error en dataset índice {idx}: {e}")
            raise


def load_models(device: torch.device) -> Tuple[CLIPTokenizer, DDPMScheduler, CLIPTextModel, AutoencoderKL, UNet2DConditionModel]:
    """Carga los componentes del modelo pre-entrenado con caché local y manejo de errores."""
    try:
        Path(MODELS_CACHE_DIR).mkdir(exist_ok=True)
        
        # Verificar si los modelos están en caché
        cached_tokenizer_path = Path(MODELS_CACHE_DIR) / "tokenizer"
        cached_scheduler_path = Path(MODELS_CACHE_DIR) / "scheduler"
        cached_text_encoder_path = Path(MODELS_CACHE_DIR) / "text_encoder"
        cached_vae_path = Path(MODELS_CACHE_DIR) / "vae"
        cached_unet_path = Path(MODELS_CACHE_DIR) / "unet"
        
        all_cached = (
            cached_tokenizer_path.exists() 
            and cached_scheduler_path.exists()
            and cached_text_encoder_path.exists()
            and cached_vae_path.exists()
            and cached_unet_path.exists()
        )
        
        if all_cached:
            logger.info(f"[INFO] Caché local de modelos encontrado en {MODELS_CACHE_DIR}/")
            logger.info("Cargando modelos desde caché local...")
            
            tokenizer = CLIPTokenizer.from_pretrained(str(cached_tokenizer_path))
            noise_scheduler = DDPMScheduler.from_pretrained(str(cached_scheduler_path))
            text_encoder = cast(
                CLIPTextModel,
                CLIPTextModel.from_pretrained(str(cached_text_encoder_path)).to(device)  # type: ignore
            )
            vae = cast(
                AutoencoderKL,
                AutoencoderKL.from_pretrained(str(cached_vae_path)).to(device)  # type: ignore
            )
            unet = cast(
                UNet2DConditionModel,
                UNet2DConditionModel.from_pretrained(str(cached_unet_path)).to(device)  # type: ignore
            )
            logger.info("[OK] Modelos cargados desde caché local")
        else:
            logger.info("Descargando modelos desde Hugging Face...")
            logger.info(f"Primera ejecución: se guardarán en caché local ({MODELS_CACHE_DIR}/)")
            
            logger.info("Cargando tokenizer...")
            tokenizer = CLIPTokenizer.from_pretrained(PRETRAINED_MODEL_NAME, subfolder="tokenizer")
            
            logger.info("Cargando scheduler...")
            noise_scheduler = DDPMScheduler.from_pretrained(PRETRAINED_MODEL_NAME, subfolder="scheduler")
            
            logger.info("Cargando text encoder...")
            text_encoder = cast(
                CLIPTextModel,
                CLIPTextModel.from_pretrained(PRETRAINED_MODEL_NAME, subfolder="text_encoder").to(device)  # type: ignore
            )
            
            logger.info("Cargando VAE...")
            vae = cast(
                AutoencoderKL,
                AutoencoderKL.from_pretrained(PRETRAINED_MODEL_NAME, subfolder="vae").to(device)  # type: ignore
            )
            
            logger.info("Cargando UNet...")
            unet = cast(
                UNet2DConditionModel,
                UNet2DConditionModel.from_pretrained(PRETRAINED_MODEL_NAME, subfolder="unet").to(device)  # type: ignore
            )
            
            # Guardar en caché local
            try:
                logger.info("Guardando modelos en caché local para futuras ejecuciones...")
                tokenizer.save_pretrained(str(cached_tokenizer_path))
                noise_scheduler.save_pretrained(str(cached_scheduler_path))
                text_encoder.save_pretrained(str(cached_text_encoder_path))
                vae.save_pretrained(str(cached_vae_path))
                unet.save_pretrained(str(cached_unet_path))
                logger.info(f"[OK] Modelos guardados en caché: {MODELS_CACHE_DIR}/")
            except Exception as e:
                logger.warning(f"[WARN] No se pudo guardar caché de modelos: {e}")
        
        logger.info("[OK] Todos los modelos cargados exitosamente")
        return tokenizer, noise_scheduler, text_encoder, vae, unet
    except Exception as e:
        logger.error(f"[ERROR] Error cargando modelos: {e}")
        raise


def load_dataset_and_dataloader(tokenizer: CLIPTokenizer) -> Tuple[Any, DataLoader]:
    """Carga el dataset y crea el dataloader con manejo de errores y caché local."""
    try:
        Path(DATA_DIR).mkdir(exist_ok=True)
        cache_path = Path(DATA_DIR) / "dataset_cache.pt"
        
        # Verificar si ya existe caché local
        if cache_path.exists():
            logger.info(f"[INFO] Caché local del dataset encontrado en {cache_path}")
            logger.info("Cargando dataset desde caché local...")
            # weights_only=False es necesario para PyTorch 2.6+ con objetos de datasets
            cached_data = torch.load(cache_path, map_location="cpu", weights_only=False)  # type: ignore
            dataset = cached_data["dataset"]
            logger.info(f"[OK] Dataset cargado desde caché. Muestras: {len(dataset)}")
        else:
            logger.info("Descargando dataset desde Hugging Face...")
            logger.info(f"Primera ejecución: se guardará en caché local ({cache_path})")
            dataset = load_dataset(DATASET_NAME, split="train")
            
            if MAX_TRAIN_SAMPLES:
                dataset = dataset.select(range(min(MAX_TRAIN_SAMPLES, len(dataset))))
            
            logger.info(f"[OK] Dataset descargado. Muestras: {len(dataset)}")
            
            # Guardar en caché local
            try:
                logger.info("Guardando dataset en caché local para futuras ejecuciones...")
                torch.save({"dataset": dataset}, cache_path)
                logger.info(f"[OK] Dataset guardado en caché: {cache_path}")
            except Exception as e:
                logger.warning(f"[WARN] No se pudo guardar caché local: {e}")
        
        train_dataset = OldBookIllustrationsDataset(dataset, tokenizer)
        train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        logger.info(f"[OK] DataLoader creado. Batches: {len(train_dataloader)}")
        return dataset, train_dataloader
    except Exception as e:
        logger.error(f"[ERROR] Error cargando dataset: {e}")
        raise


def save_checkpoint(epoch: int, unet: UNet2DConditionModel, optimizer: torch.optim.Optimizer, loss: float) -> None:
    """Guarda un checkpoint del modelo actual."""
    try:
        Path(CHECKPOINT_DIR).mkdir(exist_ok=True)
        checkpoint_path = Path(CHECKPOINT_DIR) / f"checkpoint_epoch_{epoch}.pt"
        
        torch.save({
            "epoch": epoch,
            "unet_state_dict": unet.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        }, checkpoint_path)
        
        logger.info(f"[OK] Checkpoint guardado: {checkpoint_path}")
    except Exception as e:
        logger.error(f"[ERROR] Error guardando checkpoint: {e}")


def load_checkpoint(epoch: int, unet: UNet2DConditionModel, optimizer: torch.optim.Optimizer, device: torch.device) -> Optional[float]:
    """Carga un checkpoint anterior si existe."""
    try:
        checkpoint_path = Path(CHECKPOINT_DIR) / f"checkpoint_epoch_{epoch}.pt"
        
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=device)
            unet.load_state_dict(checkpoint["unet_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            logger.info(f"[OK] Checkpoint cargado: {checkpoint_path}")
            return checkpoint["loss"]
        return None
    except Exception as e:
        logger.error(f"[WARN] Error cargando checkpoint: {e}")
        return None


def train_epoch(
    epoch: int,
    train_dataloader: DataLoader,
    unet: UNet2DConditionModel,
    text_encoder: CLIPTextModel,
    vae: AutoencoderKL,
    noise_scheduler: DDPMScheduler,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Entrena un epoch con manejo robusto de errores."""
    progress_bar = tqdm(total=len(train_dataloader), desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}")
    epoch_loss = 0.0
    failed_batches = 0

    try:
        for batch_idx, batch in enumerate(train_dataloader):
            try:
                pixel_values = batch["pixel_values"].to(device)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                with torch.no_grad():
                    # VAE encode devuelve una tupla con el encoder_posterior
                    encoder_output = vae.encode(pixel_values)  # type: ignore
                    latents = encoder_output.latent_dist.sample()  # type: ignore
                    latents = latents * 0.18215
                    encoder_hidden_states = text_encoder(input_ids=input_ids, attention_mask=attention_mask)[0]

                noise = torch.randn_like(latents)
                # Acceder a num_train_timesteps desde la configuración del scheduler
                num_train_timesteps = int(noise_scheduler.config.get("num_train_timesteps", 1000))  # type: ignore
                timesteps = torch.randint(
                    0,
                    num_train_timesteps,
                    (latents.shape[0],),
                    device=device,
                    dtype=torch.long,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)  # type: ignore
                noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample

                loss = torch.nn.functional.mse_loss(noise_pred, noise)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                epoch_loss += loss.item()
                progress_bar.set_postfix(loss=loss.item())
                progress_bar.update(1)

            except RuntimeError as e:
                logger.warning(f"[WARN] Error en batch {batch_idx}: {e}. Saltando...")
                failed_batches += 1
                optimizer.zero_grad()
                continue
            except Exception as e:
                logger.error(f"[ERROR] Error crítico en batch {batch_idx}: {e}")
                failed_batches += 1
                continue

        progress_bar.close()
        
        if len(train_dataloader) - failed_batches > 0:
            avg_loss = epoch_loss / (len(train_dataloader) - failed_batches)
            logger.info(
                f"Epoch {epoch + 1}/{NUM_EPOCHS} finalizado. "
                f"Promedio de loss: {avg_loss:.4f}. "
                f"Batches fallidos: {failed_batches}/{len(train_dataloader)}"
            )
            return avg_loss
        else:
            logger.error("Todos los batches fallaron en este epoch")
            return float('inf')

    except Exception as e:
        logger.error(f"[ERROR] Error durante el epoch: {e}")
        progress_bar.close()
        raise


def main() -> None:
    """Función principal con manejo completo de errores y capacidad de reanudar."""
    try:
        logger.info("=" * 60)
        logger.info("Iniciando entrenamiento de Stable Diffusion en CPU")
        logger.info("=" * 60)
        
        # Configuración inicial
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
        device = torch.device("cpu")
        torch.manual_seed(42)
        
        logger.info(f"Dispositivo: {device}")
        logger.info(f"Modelo base: {PRETRAINED_MODEL_NAME}")
        logger.info(f"Caché local del dataset: {DATA_DIR}/")
        logger.info(f"Caché local de modelos: {MODELS_CACHE_DIR}/")
        
        # Fase 1: Cargar modelos
        try:
            tokenizer, noise_scheduler, text_encoder, vae, unet = load_models(device)
        except Exception as e:
            logger.error("[ERROR] Fase 1 FALLIDA: No se pudieron cargar los modelos")
            return
        
        # Fase 2: Cargar dataset
        try:
            dataset, train_dataloader = load_dataset_and_dataloader(tokenizer)
        except Exception as e:
            logger.error("[ERROR] Fase 2 FALLIDA: No se pudo cargar el dataset")
            return
        
        # Configuración de optimizador
        try:
            optimizer = torch.optim.AdamW(unet.parameters(), lr=LEARNING_RATE)
            unet.train()
            text_encoder.eval()
            vae.eval()
            logger.info("[OK] Modelos configurados en modos train/eval")
        except Exception as e:
            logger.error(f"[ERROR] Error configurando optimizador: {e}")
            return
        
        # Fase 3: Entrenamiento
        logger.info("=" * 60)
        logger.info("Iniciando loop de entrenamiento")
        logger.info("=" * 60)
        
        for epoch in range(NUM_EPOCHS):
            try:
                logger.info(f"\n[>>] Epoch {epoch + 1}/{NUM_EPOCHS}")
                
                # Intentar cargar checkpoint anterior
                checkpoint_loss = load_checkpoint(epoch, unet, optimizer, device)
                
                # Entrenar epoch
                avg_loss = train_epoch(
                    epoch, train_dataloader, unet, text_encoder, vae,
                    noise_scheduler, optimizer, device
                )
                
                # Guardar checkpoint
                save_checkpoint(epoch, unet, optimizer, avg_loss)
                
            except Exception as e:
                logger.error(f"[ERROR] Error en epoch {epoch + 1}: {e}")
                logger.info("Continuando con siguiente epoch...")
                continue
        
        # Fase 4: Guardar modelo final
        try:
            logger.info("=" * 60)
            logger.info("Guardando modelo entrenado...")
            logger.info("=" * 60)
            
            # Guardar solo el UNet entrenado (el componente que fue fine-tuneado)
            unet_output_path = Path(OUTPUT_DIR) / "unet"
            unet_output_path.mkdir(parents=True, exist_ok=True)
            unet.save_pretrained(str(unet_output_path))
            logger.info(f"[OK] UNet entrenado guardado en {unet_output_path}")
            
            # Guardar también los otros componentes para referencia
            logger.info("Guardando componentes auxiliares...")
            tokenizer.save_pretrained(str(Path(OUTPUT_DIR) / "tokenizer"))
            noise_scheduler.save_pretrained(str(Path(OUTPUT_DIR) / "scheduler"))
            text_encoder.save_pretrained(str(Path(OUTPUT_DIR) / "text_encoder"))
            vae.save_pretrained(str(Path(OUTPUT_DIR) / "vae"))
            logger.info(f"[OK] Componentes guardados en {OUTPUT_DIR}/")
            
            # Crear archivo de instrucciones para usar el modelo
            instructions = """# Modelo Fine-tuneado

Este directorio contiene el UNet fine-tuneado de Stable Diffusion.

## Cómo usar el modelo:

```python
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
import torch

# Cargar el UNet fine-tuneado
unet = UNet2DConditionModel.from_pretrained("./unet")

# Cargar el pipeline original y reemplazar el UNet
pipeline = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    unet=unet,
    torch_dtype=torch.float32
)

# Generar imágenes
image = pipeline("una ilustración de un libro antiguo").images[0]
image.save("output.png")
```

## Contenido:

- **unet/**: UNet fine-tuneado (componente principal)
- **tokenizer/**: Tokenizer CLIP (sin cambios)
- **scheduler/**: Scheduler DDPM (sin cambios)
- **text_encoder/**: Text encoder CLIP (sin cambios)
- **vae/**: VAE (sin cambios)

"""
            with open(Path(OUTPUT_DIR) / "README.md", "w") as f:
                f.write(instructions)
            logger.info("[OK] README de instrucciones creado")
            
        except Exception as e:
            logger.error(f"[ERROR] Error guardando modelo: {e}")
            return
        
        logger.info("=" * 60)
        logger.info("[OK] ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
        logger.info("=" * 60)
        
    except KeyboardInterrupt:
        logger.warning("[WARN] Entrenamiento interrumpido por el usuario")
    except Exception as e:
        logger.error(f"[ERROR] Error no manejado en main: {e}")
        raise


if __name__ == "__main__":
    main()
