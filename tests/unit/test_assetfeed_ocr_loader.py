"""Offline tests for the AssetFeed OCR loader. HTTP is mocked, no API key is used."""
import base64
from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image

from extract_thinker import AssetFeedOCRConfig, DocumentLoaderAssetFeedOCR


def _image_bytes(fmt="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format=fmt)
    return buffer.getvalue()


def _response(text="hello", status=200):
    response = Mock(ok=status < 400, status_code=status)
    response.json.return_value = {"choices": [{"message": {"content": text}}]}
    return response


def test_request_shape_and_result(monkeypatch):
    post = Mock(return_value=_response("page text"))
    monkeypatch.setattr("requests.post", post)
    loader = DocumentLoaderAssetFeedOCR(AssetFeedOCRConfig(api_key="secret"))
    image = _image_bytes("PNG")

    assert loader.load(BytesIO(image)) == [{"content": "page text"}]

    args, kwargs = post.call_args
    assert args[0] == "https://api.assetfeed.com/api/v1/models/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer secret"
    assert kwargs["headers"]["User-Agent"] == "extract-thinker-assetfeed-ocr"
    assert kwargs["json"]["model"] == "assetfeed/assetfeed-ocr-v1"
    assert "stream" not in kwargs["json"]
    part = kwargs["json"]["messages"][0]["content"][0]
    assert part["type"] == "image_url"
    assert part["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(image).decode()


def test_unsupported_image_format_is_sent_as_png():
    url = DocumentLoaderAssetFeedOCR._data_url(_image_bytes("BMP"))
    assert url.startswith("data:image/png;base64,")


def test_pdf_pages_become_one_entry_each(monkeypatch):
    post = Mock(side_effect=[_response("one"), _response("two")])
    monkeypatch.setattr("requests.post", post)
    loader = DocumentLoaderAssetFeedOCR(AssetFeedOCRConfig(api_key="secret"))
    jpeg = _image_bytes("JPEG")
    loader.convert_to_images = lambda source: {0: jpeg, 1: jpeg}
    loader.can_handle = lambda source: True

    assert loader.load(BytesIO(b"%PDF-1.4")) == [{"content": "one"}, {"content": "two"}]
    assert post.call_count == 2
    assert post.call_args.kwargs["json"]["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;")


@pytest.mark.parametrize("status,message", [(401, "rejected"), (402, "credits"), (429, "rate limit")])
def test_error_statuses(monkeypatch, status, message):
    monkeypatch.setattr("requests.post", Mock(return_value=_response(status=status)))
    loader = DocumentLoaderAssetFeedOCR(AssetFeedOCRConfig(api_key="secret"))
    with pytest.raises(ValueError, match=message):
        loader.load(BytesIO(_image_bytes()))


def test_api_key_required_and_vision_rejected():
    with pytest.raises(ValueError, match="api_key"):
        AssetFeedOCRConfig(api_key="")
    loader = DocumentLoaderAssetFeedOCR(AssetFeedOCRConfig(api_key="secret"))
    with pytest.raises(ValueError):
        loader.set_vision_mode(True)
