import numpy as np
import pytest

from src import data


def _fake_records(n_patients=60, seed=0):
    rng = np.random.default_rng(seed)
    records, k = [], 0
    for p in range(n_patients):
        label = 1 + p % 3
        for _ in range(int(rng.integers(1, 30))):
            k += 1
            records.append({"id": str(k), "pid": f"P{p:03d}", "label": label})
    return records


def test_split_has_no_pid_overlap_and_covers_everything():
    records = _fake_records()
    split = data.make_split(records, seed=42)
    pid_of = {r["id"]: r["pid"] for r in records}
    pids = {name: {pid_of[i] for i in ids} for name, ids in split.items()}
    assert not (pids["train"] & pids["val"])
    assert not (pids["train"] & pids["test"])
    assert not (pids["val"] & pids["test"])
    all_ids = split["train"] + split["val"] + split["test"]
    assert sorted(all_ids) == sorted(r["id"] for r in records)
    assert len(set(all_ids)) == len(all_ids)


def test_split_ratios_are_roughly_respected_per_label():
    records = _fake_records(n_patients=150)
    split = data.make_split(records, seed=42)
    label_of = {r["id"]: r["label"] for r in records}
    for label in (1, 2, 3):
        total = sum(1 for r in records if r["label"] == label)
        share = {n: sum(1 for i in ids if label_of[i] == label) / total for n, ids in split.items()}
        assert abs(share["train"] - 0.70) < 0.08
        assert abs(share["val"] - 0.15) < 0.08
        assert abs(share["test"] - 0.15) < 0.08


def test_split_is_deterministic():
    records = _fake_records()
    assert data.make_split(records, seed=42) == data.make_split(records, seed=42)
    assert data.make_split(records, seed=42) != data.make_split(records, seed=7)


def test_overlap_assertion_fires():
    records = [{"id": "1", "pid": "A", "label": 1}, {"id": "2", "pid": "A", "label": 1}]
    with pytest.raises(AssertionError):
        data.assert_no_pid_overlap(records, {"train": ["1"], "val": ["2"], "test": []})


@pytest.mark.parametrize("sigma", [5, 10, 20])
def test_gaussian_noise_has_expected_std(sigma):
    img = np.full((256, 256), 0.5, dtype=np.float32)
    noisy = data.add_noise(img, sigma, "gaussian", rng=np.random.default_rng(0))
    assert noisy.dtype == np.float32 and noisy.shape == img.shape
    assert noisy.min() >= 0.0 and noisy.max() <= 1.0
    assert abs((noisy - img).std() - sigma / 255.0) < 0.1 * sigma / 255.0


def test_rician_noise_is_biased_in_dark_regions_and_gaussian_like_in_bright_ones():
    rng = np.random.default_rng(0)
    s = 20 / 255.0
    dark = data.add_noise(np.zeros((256, 256), np.float32), 20, "rician", rng=rng)
    # magnitude of pure noise is Rayleigh distributed: mean = s * sqrt(pi / 2)
    assert abs(dark.mean() - s * np.sqrt(np.pi / 2)) < 0.05 * s
    bright = data.add_noise(np.full((256, 256), 0.6, np.float32), 20, "rician", rng=rng)
    assert abs((bright - 0.6).std() - s) < 0.1 * s


def test_noise_is_reproducible_per_slice():
    img = np.full((32, 32), 0.5, dtype=np.float32)
    a = data.add_noise(img, 10, "gaussian", rng=data.noise_rng("17", 10, "gaussian"))
    b = data.add_noise(img, 10, "gaussian", rng=data.noise_rng("17", 10, "gaussian"))
    c = data.add_noise(img, 10, "gaussian", rng=data.noise_rng("18", 10, "gaussian"))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_unknown_noise_kind_raises():
    with pytest.raises(ValueError):
        data.add_noise(np.zeros((4, 4), np.float32), 5, "poisson")


def test_normalize_and_resize():
    raw = np.arange(256 * 256, dtype=np.int16).reshape(256, 256)
    img = data.resize_image(data.normalize(raw))
    assert img.shape == (512, 512) and img.dtype == np.float32
    assert img.min() >= 0.0 and img.max() <= 1.0
    mask = np.zeros((256, 256), bool)
    mask[100:120, 50:90] = True
    big = data.resize_mask(mask)
    assert big.shape == (512, 512) and big.dtype == bool
    assert big.sum() == 4 * mask.sum()
    assert data.normalize(np.full((8, 8), 7)).max() == 0.0
