"""Spatial chunks must compute the same convolution, including a short final chunk."""
import pytest
import torch

from library.qwen_image_autoencoder_kl import ChunkedConv2d


@pytest.mark.parametrize("height,width", [(32, 16), (33, 17), (128, 8), (129, 9)])
@pytest.mark.parametrize("kernel,stride,padding", [(1, 1, 0), (3, 1, 1), (3, 2, 0)])
@pytest.mark.parametrize("chunk_size", [2, 4, 16])
def test_chunked_conv_matches_unchunked(height, width, kernel, stride, padding, chunk_size):
    torch.manual_seed(12)
    conv = ChunkedConv2d(3, 4, kernel, stride=stride, padding=padding).eval()
    x = torch.randn(1, 3, height, width)
    with torch.no_grad():
        expected = conv(x)
        conv.spatial_chunk_size = chunk_size
        actual = conv(x)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
