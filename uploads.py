"""Safe handling of uploaded images."""
import re
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile

# Only these types are accepted. The suffix comes from the declared type, never
# from the client's file name.
IMAGE_SUFFIXES = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def safe_name(filename: str | None, suffix: str) -> str:
    """
    A file name that cannot leave its folder.

    The client chooses `filename`, so "../../app.py" or "/etc/cron.d/x" are
    possible. Keep only the last path part, replace anything that is not a
    plain character, and add a random part so two uploads never collide.
    """
    # Treat both slash styles as separators, whatever the server's OS.
    last_part = re.split(r"[\\/]", filename or "")[-1]
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(last_part).stem)[:40].strip("._") or "upload"

    return f"{stem}_{uuid.uuid4().hex[:12]}{suffix}"


async def save_upload(image: UploadFile, directory: Path) -> Path:
    """Write an uploaded image into `directory` and return its path."""
    suffix = IMAGE_SUFFIXES.get(image.content_type)

    if suffix is None:
        raise HTTPException(status_code=400, detail="Please upload a valid image (jpg, png, webp)")

    data = await image.read(MAX_UPLOAD_BYTES + 1)

    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / safe_name(image.filename, suffix)
    path.write_bytes(data)

    return path
