import base64
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Dict, List, Union

import requests
from PIL import Image

from extract_thinker.document_loader.cached_document_loader import CachedDocumentLoader

ASSETFEED_MODELS_URL = "https://api.assetfeed.com/api/v1/models"
MAX_IMAGE_BYTES = 15 * 1024 * 1024
IMAGE_MIME_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "GIF": "image/gif"}
_STATUS_LABELS = {
    401: "AssetFeed rejected the API key (401)",
    402: "Not enough AssetFeed credits (402)",
    429: "AssetFeed rate limit exceeded (429)",
}


@dataclass
class AssetFeedOCRConfig:
    """Configuration for the AssetFeed OCR loader.

    Args:
        api_key: AssetFeed API key
        model: OCR model to use
        base_url: Models API base URL
        timeout: Request timeout in seconds
    """
    api_key: str
    model: str = "assetfeed/assetfeed-ocr-v1"
    base_url: str = ASSETFEED_MODELS_URL
    timeout: float = 60.0

    def __post_init__(self):
        if not self.api_key:
            raise ValueError("api_key is required")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")


class DocumentLoaderAssetFeedOCR(CachedDocumentLoader):
    """Loader that reads images and PDF pages with the AssetFeed OCR model.

    Each image or PDF page is sent in its own chat completions request and comes back
    as plain text, so the result has one ``{"content": text}`` entry per page.
    """
    SUPPORTED_FORMATS = ["png", "jpg", "jpeg", "webp", "gif", "pdf"]

    def __init__(self, config: AssetFeedOCRConfig):
        super().__init__()
        self.config = config

    def load(self, source: Union[str, BytesIO]) -> List[Dict[str, Any]]:
        """Run OCR on an image or PDF (file path or BytesIO).

        Returns:
            A list with one dictionary per page; ``content`` holds the text of the page.
        """
        if not self.can_handle(source):
            raise ValueError(f"Cannot handle source: {source}")
        try:
            pages = self.convert_to_images(source)
            return [{"content": self._ocr(pages[index])} for index in sorted(pages)]
        except Exception as e:
            raise ValueError(f"Error processing document: {e}") from e

    def can_handle_vision(self, source: Union[str, BytesIO]) -> bool:
        return False

    def set_vision_mode(self, enabled: bool = True):
        if enabled:
            raise ValueError("Vision mode is not supported in the AssetFeed OCR loader.")

    @staticmethod
    def _data_url(image_bytes: bytes) -> str:
        """Return the image as a base64 data URL, converting formats the API does not read to PNG."""
        with Image.open(BytesIO(image_bytes)) as image:
            mime_type = IMAGE_MIME_TYPES.get(image.format or "")
            if mime_type is None:
                buffer = BytesIO()
                image.convert("RGB").save(buffer, format="PNG")
                image_bytes, mime_type = buffer.getvalue(), "image/png"
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("Image is larger than the 15 MB limit of the AssetFeed OCR API.")
        return f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"

    def _ocr(self, image_bytes: bytes) -> str:
        payload = {
            "model": self.config.model,
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": self._data_url(image_bytes)}}],
            }],
        }
        response = requests.post(
            f"{self.config.base_url.rstrip('/')}/chat/completions",
            json=payload,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "User-Agent": "extract-thinker-assetfeed-ocr",
            },
            timeout=self.config.timeout,
        )
        if not response.ok:
            label = _STATUS_LABELS.get(response.status_code, f"AssetFeed API error ({response.status_code})")
            raise ValueError(label)
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ValueError("AssetFeed API returned an OCR response without text.") from e
        if not isinstance(content, str):
            raise ValueError("AssetFeed API returned an OCR response without text.")
        return content
