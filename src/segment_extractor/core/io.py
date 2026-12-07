import json
from pathlib import Path
import numpy as np


def load_grayscale_image(source: str | Path | bytes | np.ndarray) -> np.ndarray:
    """Load an image from a file path, raw bytes, or ndarray as a 2D uint8 grayscale array.

    - ndarray: returns as-is if already 2D, or converts BGR -> grayscale if 3D.
    - bytes/bytearray: decodes compressed image bytes directly into grayscale.
    - str/Path: validates existence and reads the file from disk in grayscale mode.
    """
    import cv2

    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return source.astype(np.uint8, copy=False)
        if source.ndim == 3:
            return cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        raise ValueError(f"Unsupported image array dimensions: {source.ndim}")

    if isinstance(source, (bytes, bytearray)):
        buf = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Failed to decode image bytes.")
        return img

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image file: {path}")
    return img


def segments_to_json(segments: list[np.ndarray]) -> str:
    """Serialize a list of (K, 2) segment arrays into a JSON string [[[x, y], ...], ...]."""
    return json.dumps([seg.tolist() for seg in segments])


def save_segments_json(segments: list[np.ndarray], path: str | Path) -> Path:
    """Write serialized segments to a JSON file and return the output Path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(segments_to_json(segments), encoding="utf-8")
    return out_path


def load_segments_json(path: str | Path) -> list[np.ndarray]:
    """Read a segments JSON file back into a list of (K, 2) float64 numpy arrays."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [np.asarray(seg, dtype=float) for seg in data]
