# AssetFeed OCR Document Loader

The AssetFeed OCR loader reads images and PDF pages with the [AssetFeed OCR model](https://assetfeed.com/models/ocr) (`assetfeed/assetfeed-ocr-v1`) and returns the text of each page.

## Supported Formats

- png
- jpg/jpeg
- webp
- gif
- pdf (each page is rendered to an image first)

## Usage

Create an API key at [assetfeed.com/api-keys](https://assetfeed.com/api-keys); see [pricing](https://assetfeed.com/pricing).

```python
import os
from extract_thinker import DocumentLoaderAssetFeedOCR, AssetFeedOCRConfig

config = AssetFeedOCRConfig(api_key=os.environ["ASSETFEED_API_KEY"])
loader = DocumentLoaderAssetFeedOCR(config)

pages = loader.load("path/to/document.pdf")
for page in pages:
    print(page["content"])
```

## Configuration

| Option | Default | Description |
|--------|---------|-------------|
| `api_key` | required | AssetFeed API key, sent as a Bearer token. |
| `model` | `assetfeed/assetfeed-ocr-v1` | OCR model name. |
| `base_url` | `https://api.assetfeed.com/api/v1/models` | Base URL; requests go to `<base_url>/chat/completions`. |
| `timeout` | `60.0` | Request timeout in seconds. |

## Behavior

- Each image or PDF page is sent in its own non-streaming chat completions request, so the result has one entry per page.
- The model returns the text it reads as plain text. It does not take a prompt and does not return bounding boxes or images.
- Images must be 15 MB or smaller; PNG, JPEG, WebP and GIF are sent as they are, other formats are converted to PNG.
- Vision mode is not supported.
- Errors for an invalid key (401), missing credits (402) and rate limiting (429) are raised as `ValueError` with a short message.
