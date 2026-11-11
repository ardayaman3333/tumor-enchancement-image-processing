import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import unet  # noqa: E402


def _toy_arrays(n=8, size=64, seed=0):
    rng = np.random.default_rng(seed)
    images = np.zeros((n, size, size), np.float32)
    masks = np.zeros((n, size, size), bool)
    y, x = np.ogrid[:size, :size]
    for k in range(n):
        cy, cx, r = rng.integers(16, size - 16), rng.integers(16, size - 16), rng.integers(6, 12)
        masks[k] = (y - cy) ** 2 + (x - cx) ** 2 <= r ** 2
        images[k] = 0.2 + 0.05 * rng.standard_normal((size, size))
        images[k][masks[k]] += 0.5
    return np.clip(images, 0, 1), masks


def test_output_shape_and_parameter_count():
    model = unet.build_unet(base=8)
    out = model(torch.zeros(2, 1, 64, 64))
    assert out.shape == (2, 1, 64, 64)
    full = unet.build_unet(base=32)
    assert len(full.encoders) == 4 and len(full.decoders) == 4
    assert full.encoders[0][0].out_channels == 32
    n_params = sum(p.numel() for p in full.parameters())
    assert 7e6 < n_params < 9e6


def test_dice_loss_is_zero_for_a_perfect_prediction_and_one_for_a_disjoint_one():
    target = torch.zeros(2, 1, 16, 16)
    target[:, :, 4:8, 4:8] = 1.0
    assert float(unet.dice_loss(target.clone(), target)) == pytest.approx(0.0, abs=1e-6)
    wrong = torch.zeros_like(target)
    wrong[:, :, 10:14, 10:14] = 1.0
    assert float(unet.dice_loss(wrong, target, eps=1e-6)) == pytest.approx(1.0, abs=1e-4)


def test_loss_decreases_on_a_toy_overfit_batch():
    torch.manual_seed(0)
    images, masks = _toy_arrays(n=4, size=64)
    x = torch.from_numpy(images)[:, None]
    y = torch.from_numpy(masks.astype(np.float32))[:, None]
    model = unet.build_unet(base=8)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = float(unet.bce_dice_loss(model(x), y))
    for _ in range(80):
        opt.zero_grad()
        loss = unet.bce_dice_loss(model(x), y)
        loss.backward()
        opt.step()
    assert float(loss) < 0.5 * first


def test_dataset_augmentation_keeps_shapes_and_binary_masks():
    images, masks = _toy_arrays(n=4, size=64)
    plain = unet.SliceDataset(images, masks, augment=False)
    x, y = plain[0]
    assert x.shape == (1, 64, 64) and y.shape == (1, 64, 64)
    assert torch.equal(x[0], torch.from_numpy(images[0]))
    aug = unet.SliceDataset(images, masks, augment=True, seed=1)
    xa, ya = aug[0]
    assert xa.shape == (1, 64, 64) and set(torch.unique(ya).tolist()) <= {0.0, 1.0}
    assert abs(float(ya.sum()) - float(y.sum())) < 0.2 * float(y.sum())  # rotation keeps the area


def test_resize_helpers():
    img = np.random.default_rng(0).random((512, 512)).astype(np.float32)
    assert unet.to_net_size(img).shape == (256, 256)
    mask = np.zeros((512, 512), bool)
    mask[100:200, 100:200] = True
    small = unet.mask_to_net_size(mask)
    assert small.shape == (256, 256) and small.dtype == bool and small.sum() == 2500


def test_train_and_predict_on_toy_data(tmp_path):
    images, masks = _toy_arrays(n=16, size=64)
    arrays = ((images[:12], masks[:12]), (images[12:], masks[12:]))
    model, history = unet.train(None, None, input_kind="raw", epochs=3, batch_size=4, base=4, device="cpu",
                                arrays=arrays, results_dir=tmp_path, verbose=False)
    assert len(history) == 3 and {"epoch", "train_loss", "val_loss", "val_dice"} <= set(history[0])
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert (tmp_path / "unet_raw.pt").exists() and (tmp_path / "unet_history_raw.csv").exists()
    prob = unet.predict(model, np.random.default_rng(0).random((128, 128)).astype(np.float32))
    assert prob.shape == (128, 128) and prob.dtype == np.float32
    assert 0.0 <= prob.min() and prob.max() <= 1.0
    reloaded = unet.load_model(tmp_path / "unet_raw.pt", device="cpu")
    assert np.allclose(unet.predict(reloaded, images[0]), unet.predict(model, images[0]), atol=1e-5)


def test_invalid_input_kind_raises():
    with pytest.raises(ValueError):
        unet.train([], [], input_kind="pretrained")
