"""v11.1 explicit-path image geometry (ksp11.spatial pure helpers; numpy only, no torch): a label pixel (u, v) of the
upright 256 frame -> 224 resize -> CenterCrop 212 @ 6 -> resize back to 224 -> resize to the corr input -> patch on the
corr grid, the exact inverse for drawing, and the auxiliary-loss targets."""
import numpy as np
import pytest

from ksp11 import spatial as SP


def resize_bilinear(img, out):
    """numpy twin of F.interpolate(mode='bilinear', align_corners=False, antialias=False) for a (H, W) image: source
    coordinate (j + 0.5) H / out - 0.5, negative coordinates clamped to 0, the last row / column repeated."""
    H, W = img.shape

    def axis(n_in, n_out):
        s = np.maximum((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0.0)
        i0 = np.minimum(np.floor(s).astype(int), n_in - 1)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, s - i0
    y0, y1, wy = axis(H, out)
    x0, x1, wx = axis(W, out)
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return top * (1 - wy)[:, None] + bot * wy[:, None]


def chain(img256, corr_input=448):
    """The dataset decode (256 -> 224), BPP's eval CenterCrop(212) + Resize(224), prepare_corr's resize to corr_input."""
    x = resize_bilinear(img256, 224)
    side, off = SP.center_crop_box(224, 0.95)
    x = x[off:off + side, off:off + side]
    x = resize_bilinear(x, 224)
    return resize_bilinear(x, corr_input)


def test_center_crop_box_is_bpp_and_torchvision():
    assert SP.center_crop_box() == (212, 6) and SP.center_crop_box(224, 0.95, 212) == (212, 6)
    assert SP.center_crop_box(224, 0.9) == (201, 12)             # round(11.5) = 12 (Python rounding = torchvision's)
    assert SP.center_crop_box(225, 0.95) == (213, 6)
    with pytest.raises(ValueError):
        SP.center_crop_box(224, 1.5)


def test_patch_of_pixel_centre_corners_and_crop_border():
    idx, ins = SP.patch_of_pixel([128.0, 128.0], 448)            # image centre -> x_n = 0.5 -> patch (14, 14)
    assert ins and int(idx) == 14 * 28 + 14
    idx, ins = SP.patch_of_pixel([128.0, 128.0], 224)
    assert ins and int(idx) == 7 * 14 + 7
    # the crop starts at 224-px column 6 = 256-px u 6 x 256 / 224 and ends before 218 x 256 / 224
    lo, hi = 6 * 256 / 224, 218 * 256 / 224
    px = np.array([[lo, 100.0], [lo - 1e-6, 100.0], [hi - 1e-6, 100.0], [hi, 100.0], [0.0, 0.0], [np.nan, 5.0],
                   [255.9, 255.9]])
    idx, ins = SP.patch_of_pixel(px, 448)
    assert ins.tolist() == [True, False, True, False, False, False, False]
    assert idx.tolist()[1::2] == [-1, -1, -1] and idx[0] % 28 == 0 and idx[2] % 28 == 27
    assert idx.dtype == np.int64 and idx.shape == (7,)
    # (B, n_obj, 2) -> (B, n_obj); the 28-grid patch lies inside its 14-grid parent
    g = np.random.default_rng(0)
    pts = g.uniform(8.0, 248.0, size=(5, 3, 2))
    i28, a = SP.patch_of_pixel(pts, 448)
    i14, b = SP.patch_of_pixel(pts, 224)
    assert i28.shape == (5, 3) and a.all() and b.all()
    assert np.array_equal((i28 // 28) // 2 * 14 + (i28 % 28) // 2, i14)
    with pytest.raises(ValueError):
        SP.patch_of_pixel(pts, 336)
    with pytest.raises(ValueError):
        SP.patch_of_pixel(np.zeros((4, 3)), 448)


def test_exact_inverse_for_drawing():
    g = np.random.default_rng(1)
    pts = g.uniform(10.0, 245.0, size=(50, 2))
    xy, ins = SP.corr_coords_of_pixel(pts, 448)
    assert ins.all() and np.allclose(SP.pixel_of_corr_coords(xy, 448), pts, atol=1e-9)
    assert np.allclose(SP.corr_coords_of_pixel(pts, 448, corr_px=392)[0], xy * 392 / 448, atol=1e-9)   # DINOv2 448
    every = np.arange(28 * 28)
    centres = SP.pixel_of_patch(every, 448)
    back, inside = SP.patch_of_pixel(centres, 448)
    assert inside.all() and np.array_equal(back, every)
    c_xy, _ = SP.corr_coords_of_pixel(centres, 448)              # patch centres on the 448 input: (j + 0.5) 16
    assert np.allclose(c_xy, (np.stack([every % 28, every // 28], 1) + 0.5) * 16.0, atol=1e-9)
    tl, br = SP.pixel_of_patch(every, 448, at=(0.0, 0.0)), SP.pixel_of_patch(every, 448, at=(1.0, 1.0))
    assert np.allclose(br - tl, 212 / 28 * 256 / 224) and np.allclose((tl + br) / 2, centres)
    assert np.isnan(SP.pixel_of_patch(np.array([-1, 3]), 448)[0]).all()
    assert np.array_equal(SP.patch_of_pixel(SP.pixel_of_patch(np.arange(196), 224), 224)[0], np.arange(196))


@pytest.mark.parametrize('corr_input', [448, 224])
def test_the_resize_crop_chain_moves_a_blob_where_the_mapping_says(corr_input):
    """End to end on images: a small blob drawn at (u, v) in the 256 frame lands, after the numpy twin of the real
    resize / crop chain, at corr_coords_of_pixel(u, v) (centroid within a fraction of a pixel) and in patch_of_pixel's
    patch."""
    g = np.random.default_rng(2)
    for _ in range(12):
        i, j = (int(x) for x in g.integers(30, 226, size=2))      # row, column of the blob centre pixel
        img = np.zeros((256, 256))
        img[i - 1:i + 2, j - 1:j + 2] = 1.0
        out = chain(img, corr_input)
        w = out / out.sum()
        rows, cols = np.mgrid[0:corr_input, 0:corr_input]
        centroid = np.array([(w * (cols + 0.5)).sum(), (w * (rows + 0.5)).sum()])       # edge coordinates
        label = np.array([j + 0.5, i + 0.5])                     # the blob centre pixel's centre (u, v)
        xy, ins = SP.corr_coords_of_pixel(label, corr_input)
        assert ins and np.allclose(centroid, xy, atol=0.35), (label, centroid, xy)
        idx, _ = SP.patch_of_pixel(label, corr_input)
        G = corr_input // 16
        assert int(idx) == int(np.floor(xy[1] / 16)) * G + int(np.floor(xy[0] / 16))


def test_corr_targets():
    px = np.array([[[128.0, 128.0], [50.0, 60.0], [np.nan, np.nan]],
                   [[1.0, 1.0], [200.0, 30.0], [100.0, 100.0]]])              # (B = 2, n_obj = 3, 2)
    vis = np.array([[True, True, True], [True, False, True]])
    obj = np.array([0, -1, 1, 2, 3])
    t = SP.corr_targets(obj, px, vis, 448)
    want = lambda b, o: int(SP.patch_of_pixel(px[b, o], 448)[0])          # noqa: E731
    assert t.shape == (2, 5) and t.dtype == np.int64
    assert t[0].tolist() == [want(0, 0), -1, want(0, 1), -1, -1]        # NaN pixel, object 3 >= n_obj
    assert t[1].tolist() == [-1, -1, -1, want(1, 2), -1]                # outside the crop, invisible
    assert SP.corr_targets(obj, px, vis, 448, n_obj=1)[0].tolist() == [want(0, 0), -1, -1, -1, -1]
    assert SP.corr_targets(np.zeros(0, np.int64), px, vis).shape == (2, 0)
    with pytest.raises(ValueError):
        SP.corr_targets(obj, px[0], vis[0])


def test_corr_targets_dst_by_candidate_kind():
    """v11.1b corr_dst_target next_rest: destination columns (release / transit_end) from the next-rest rows, the
    others from the current rows; dst None / all False = corr_targets exactly (the v11.1 targets)."""
    g = np.random.default_rng(4)
    px = g.uniform(20.0, 236.0, size=(3, 2, 2))
    vis = np.ones((3, 2), bool)
    px_dst = g.uniform(20.0, 236.0, size=(3, 2, 2))
    vis_dst = np.array([[True, True], [False, True], [True, True]])
    obj = np.array([0, 0, 1, -1])                       # e.g. grasp, release (same object), transit_end, random
    dst = np.array([False, True, True, False])
    for ci in (448, 224):
        cur, nxt = SP.corr_targets(obj, px, vis, ci), SP.corr_targets(obj, px_dst, vis_dst, ci)
        t = SP.corr_targets_dst(obj, dst, px, vis, px_dst, vis_dst, ci)
        assert t.dtype == np.int64 and t.shape == (3, 4)
        assert np.array_equal(t[:, ~dst], cur[:, ~dst]) and np.array_equal(t[:, dst], nxt[:, dst])
        assert t[1, 1] == -1 and t[1, 0] >= 0 and (t[:, 3] == -1).all()          # invisible at its rest; no object
        assert not np.array_equal(t[:, 1], cur[:, 1])                           # the release follows the destination
        assert np.array_equal(SP.corr_targets_dst(obj, None, px, vis, corr_input=ci), cur)
        assert np.array_equal(SP.corr_targets_dst(obj, np.zeros(4, bool), px, vis, None, None, ci), cur)
    kw = dict(crop_size=200, model=224)
    assert np.array_equal(SP.corr_targets_dst(obj, dst, px, vis, px_dst, vis_dst, 448, **kw)[:, dst],
                          SP.corr_targets(obj, px_dst, vis_dst, 448, **kw)[:, dst])
    with pytest.raises(ValueError, match='next-rest rows'):
        SP.corr_targets_dst(obj, dst, px, vis, None, None)
    with pytest.raises(ValueError, match='dst mask'):
        SP.corr_targets_dst(obj, dst[:3], px, vis, px_dst, vis_dst)


def test_spatial_imports_without_torch_only_the_torch_classes_refuse():
    try:
        import torch  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match='torch'):
            SP.FrozenSpatialBackbone('dinov3_b16', '', 224)
    assert SP.input_sizes('dinov3_b16') == (224, 448) and SP.input_sizes('dinov2_b14') == (196, 392)
