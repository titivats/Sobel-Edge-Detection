from __future__ import annotations

import os
from pathlib import Path

SUPPORTED_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def find_images(input_path: Path, output_dir: Path | None = None) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in SUPPORTED_EXTENSIONS else []

    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    generated = (
        {(output_dir / name).resolve() for name in ("annotated", "sobel_edges")}
        if output_dir is not None
        else set()
    )
    images = []
    for root, directories, files in os.walk(input_path):
        folder = Path(root)
        if generated:
            directories[:] = [d for d in directories if (folder / d).resolve() not in generated]
        for name in files:
            path = folder / name
            if path.suffix.lower() in SUPPORTED_EXTENSIONS and path.is_file():
                images.append(path)
    return sorted(images)
