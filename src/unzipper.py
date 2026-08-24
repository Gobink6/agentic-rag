import zipfile
import shutil
from pathlib import Path


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".jpg",
    ".jpeg",
    ".png",
}


def extract_zip(zip_path: str, output_dir: str):
    
    output = Path(output_dir)

    # Start clean
    if output.exists():
        shutil.rmtree(output)

    output.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:

        for file in zip_ref.namelist():
            path = Path(file)

            # Ignore folders
            if file.endswith("/"):
                continue

            # Ignore macOS files
            if path.name.startswith("."):
                continue

            # Only extract supported documents
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            zip_ref.extract(file, output)

    return output
