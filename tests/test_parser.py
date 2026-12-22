"""The C++ nvinfer parser, compiled against a stand-in header, must return exactly what reference.decode() returns."""

import subprocess

import numpy as np
import pytest

from rfdetr_deepstream.reference import clip_masks_to_boxes, decode, decode_masks, mask_box_region


def _parse(harness, tmp_path, dets, labels, net_w, net_h, thresholds):
    blob = tmp_path / "in.bin"
    with open(blob, "wb") as f:
        for d, lab in zip(dets, labels):
            f.write(d.astype(np.float32).tobytes())
            f.write(lab.astype(np.float32).tobytes())
    n, q, c = labels.shape
    run = subprocess.run([str(harness), str(blob), str(n), str(q), str(c), str(net_w), str(net_h),
                          *map(str, thresholds)], capture_output=True, text=True)
    per_image = [[] for _ in range(n)]
    for line in run.stdout.splitlines():
        img, cls, left, top, w, h, score = line.split()
        per_image[int(img)].append((int(cls), float(left), float(top), float(left) + float(w),
                                    float(top) + float(h), float(score)))
    return run.returncode, per_image, run.stderr


@pytest.mark.parametrize("background", [None, -1])
def test_parser_matches_reference(parser_harness, tmp_path, background):
    rng = np.random.default_rng(3)
    n, q, c, w, h = 8, 300, 4, 1280, 720
    dets = rng.uniform(-0.1, 1.1, (n, q, 4)).astype(np.float32)   # some boxes outside the image: clipping
    labels = rng.normal(-4, 3, (n, q, c)).astype(np.float32)
    labels[0, :5] = 2.0                                            # ties: lower flat index first
    thresholds = [0.5] * c
    if background is not None:
        thresholds[background] = 1.0                               # how the config excludes the background slot
    code, parsed, err = _parse(parser_harness, tmp_path, dets, labels, w, h, thresholds)
    assert code == 0, err
    for i in range(n):
        ref = decode(dets[i], labels[i], w, h, threshold=0.5, background_class_id=background)
        assert [p[0] for p in parsed[i]] == ref.class_id.tolist()
        if len(ref.class_id):
            np.testing.assert_allclose([p[1:5] for p in parsed[i]], ref.xyxy, atol=2e-3)
            np.testing.assert_allclose([p[5] for p in parsed[i]], ref.confidence, rtol=1e-6)


def test_parser_rejects_class_count_mismatch(parser_harness, tmp_path):
    dets, labels = np.full((1, 2, 4), 0.5), np.zeros((1, 2, 3))
    # The model has 3 class slots, but only 2 per-class thresholds are configured.
    code, _, err = _parse(parser_harness, tmp_path, dets, labels, 100, 100, [0.5, 0.5])
    assert code == 4 and "num-detected-classes" in err


def _parse_seg(harness, tmp_path, dets, labels, masks, net_w, net_h, thresholds):
    blob, mask_file = tmp_path / "in.bin", tmp_path / "masks.bin"
    with open(blob, "wb") as f:
        for arrays in zip(dets, labels, masks):
            for a in arrays:
                f.write(a.astype(np.float32).tobytes())
    n, q, c = labels.shape
    run = subprocess.run([str(harness), "seg", str(blob), *map(str, (n, q, c, *masks.shape[2:], net_w, net_h)),
                          str(mask_file), *map(str, thresholds)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    probs = np.fromfile(mask_file, np.float32)
    per_image, pos = [[] for _ in range(n)], 0
    for line in run.stdout.splitlines():
        v = line.split()
        w, h = int(v[7]), int(v[8])
        per_image[int(v[0])].append((int(v[1]), [float(x) for x in v[2:6]], probs[pos:pos + w * h].reshape(h, w)))
        pos += w * h
    assert pos == probs.size
    return per_image


@pytest.mark.parametrize("net_w, net_h", [(320, 200), (61, 47)])
def test_seg_parser_matches_reference(seg_harness, tmp_path, net_w, net_h):
    rng = np.random.default_rng(0)
    n, q, c, hm, wm = 4, 30, 4, 20, 24
    dets = rng.uniform(-0.2, 1.2, (n, q, 4)).astype(np.float32)
    dets[0, 0] = [2, 2, 0.1, 0.1]                                  # outside the frame
    labels = rng.normal(-1, 2, (n, q, c)).astype(np.float32)
    labels[0, 0, 0] = 6
    masks = rng.normal(0, 3, (n, q, hm, wm)).astype(np.float32)
    parsed = _parse_seg(seg_harness, tmp_path, dets, labels, masks, net_w, net_h, [0.5] * (c - 1) + [1.0])
    for i in range(n):
        ref = clip_masks_to_boxes(decode_masks(dets[i], labels[i], masks[i], net_w, net_h, 0.5,
                                               background_class_id=-1))
        assert [p[0] for p in parsed[i]] == ref.class_id.tolist()
        for (_, box, prob), xyxy, mask in zip(parsed[i], ref.xyxy, ref.masks):
            np.testing.assert_allclose([box[0], box[1], box[0] + box[2], box[1] + box[3]], xyxy, atol=2e-3)
            x0, y0, x1, y1 = mask_box_region(xyxy, net_w, net_h)
            np.testing.assert_array_equal(prob > 0.5, mask[y0:y1, x0:x1])   # segmentation-threshold=0.5


def test_seg_parser_mask_probabilities(seg_harness, tmp_path):
    """The vectorised sigmoid: close to the real one everywhere, and > 0.5 exactly for a positive logit."""
    special = [0.0, -0.0, 1e-30, -1e-30, 1e-9, -1e-9, 1e-7, -1e-7, 88.0, -88.0, 1e6, -1e6, np.inf, -np.inf, np.nan]
    logits = np.concatenate([special, np.linspace(-90, 90, 64 * 64 - len(special))]).astype(np.float32)
    dets, labels = np.array([[[0.5, 0.5, 1, 1]]]), np.array([[[5.0]]])  # one box over a frame of the mask's size
    ((_, _, prob),), = _parse_seg(seg_harness, tmp_path, dets, labels, logits.reshape(1, 1, 64, 64), 64, 64, [0.5])
    prob = prob.ravel()
    finite = np.isfinite(logits)
    with np.errstate(over="ignore"):
        expected = 1 / (1 + np.exp(-logits[finite].astype(np.float64)))
    np.testing.assert_allclose(prob[finite], expected, atol=2e-6)
    np.testing.assert_array_equal(prob[finite] > 0.5, logits[finite] > 0)
