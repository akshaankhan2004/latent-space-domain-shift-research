import pytest
import torch

from domain_shift.data.corruptions import ARTIFICIAL_NOISES, FACE_CORRUPTIONS, add_noise, corrupt_faces


@pytest.mark.parametrize("kind", ARTIFICIAL_NOISES)
def test_noise_is_reproducible_and_grows_with_the_level(kind):
    images = torch.rand(8, 3, 32, 32)

    def change(level):
        return (add_noise(images, kind, level, torch.Generator().manual_seed(0)) - images).abs().mean()

    assert change(0.0) == 0
    assert change(0.2) == change(0.2)
    assert change(0.2) < change(0.8)


@pytest.mark.parametrize("kind", FACE_CORRUPTIONS)
def test_face_corruptions_stay_in_range_and_grow_with_severity(kind):
    generator = torch.Generator().manual_seed(0)
    images = torch.nn.functional.interpolate(torch.rand(4, 3, 28, 28, generator=generator), size=224, mode="bilinear")
    changes = []
    for severity in (1, 5):
        result = corrupt_faces(images, kind, severity)
        assert result.shape == images.shape
        assert 0 <= result.min() and result.max() <= 1
        changes.append((result - images).abs().mean())
    assert 0 < changes[0] < changes[1]
