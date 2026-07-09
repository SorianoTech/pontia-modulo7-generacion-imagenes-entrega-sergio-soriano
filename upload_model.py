from pathlib import Path
from huggingface_hub import login, upload_folder

login()

script_dir = Path(__file__).parent.resolve()
folder_path = script_dir / "trained_model"

upload_folder(
    folder_path=str(folder_path),
    repo_id="SorianoTech/pontia-generador-imagenes-vintage",
    repo_type="model"
)
