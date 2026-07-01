import numpy as np

from roi_zoom import LanczosUpscaler
from sam2_guided import MotionGuidedSAM2


def _default_masks(_box):
    masks = np.zeros((3, 24, 24), dtype=bool)
    masks[0, 2:10, 2:10] = True
    masks[1, 12:20, 12:20] = True
    masks[2, 2:10, 2:10] = True
    scores = np.array([0.25, 0.75, 0.95], dtype=np.float32)
    return masks, scores


class FakePredictor:
    """Mimics SAM2ImagePredictor batching: (C,H,W) results for one prompt,
    (B,C,H,W) for a prompt batch."""

    def __init__(self, mask_builder=_default_masks):
        self.calls = []
        self.mask_builder = mask_builder

    def set_image(self, frame):
        self.frame_shape = frame.shape

    def predict(self, point_coords=None, point_labels=None, box=None,
                multimask_output=False):
        self.calls.append({
            "point_coords": point_coords,
            "point_labels": point_labels,
            "box": box,
            "multimask_output": multimask_output,
        })
        boxes = np.asarray(box).reshape(-1, 4)
        per_box = [self.mask_builder(b) for b in boxes]
        if len(per_box) == 1:
            masks, scores = per_box[0]
            return masks, scores, None
        masks = np.stack([m for m, _ in per_box])
        scores = np.stack([s for _, s in per_box])
        return masks, scores, None


def test_motion_guided_sam2_quality_prompts_return_deduped_candidates():
    predictor = FakePredictor()
    gen = MotionGuidedSAM2(predictor, device="cpu")
    frame = np.zeros((24, 24, 3), dtype=np.uint8)

    out = gen.generate_from_rois(frame, [(0, 0, 24, 24)])

    # one batched predict per prompt kind: box, center, center+negatives
    assert len(predictor.calls) == 3
    assert predictor.calls[0]["point_coords"] is None
    assert np.asarray(predictor.calls[0]["box"]).shape == (1, 4)
    assert predictor.calls[1]["point_labels"].tolist() == [[1]]
    assert predictor.calls[2]["point_labels"].tolist() == [[1, 0, 0, 0, 0]]
    assert all(c["multimask_output"] for c in predictor.calls)
    assert len(out) == 2
    assert [r["bbox"] for r in out] == [[2, 2, 8, 8], [12, 12, 8, 8]]
    assert out[0]["predicted_iou"] > out[1]["predicted_iou"]


def test_multiple_rois_are_batched_and_masks_cropped_to_roi():
    def builder(box):
        x0 = int(box[0])
        masks = np.zeros((3, 24, 24), dtype=bool)
        if x0 == 0:
            masks[:, 4:9, 3:8] = True     # inside ROI 0
            masks[:, 4:9, 13:16] = True   # spill outside ROI 0: must be cropped
            scores = np.array([0.2, 0.5, 0.9], dtype=np.float32)
        else:
            masks[:, 6:11, 14:20] = True  # inside ROI 1
            scores = np.array([0.2, 0.5, 0.8], dtype=np.float32)
        return masks, scores

    predictor = FakePredictor(mask_builder=builder)
    gen = MotionGuidedSAM2(predictor, device="cpu")
    frame = np.zeros((24, 24, 3), dtype=np.uint8)

    out = gen.generate_from_rois(frame, [(0, 0, 12, 24), (12, 0, 12, 24)])

    # 3 prompt kinds, each one predict call covering both ROIs
    assert len(predictor.calls) == 3
    assert np.asarray(predictor.calls[0]["box"]).shape == (2, 4)
    assert predictor.calls[1]["point_coords"].shape == (2, 1, 2)
    assert predictor.calls[2]["point_labels"].shape == (2, 5)
    assert [r["bbox"] for r in out] == [[3, 4, 5, 5], [14, 6, 6, 5]]
    assert not out[0]["segmentation"][:, 12:].any()  # spill removed
    assert [round(r["predicted_iou"], 6) for r in out] == [0.9, 0.8]


class FakeZoomPredictor:
    """Sequential-only predictor: crops arrive via set_image."""

    def __init__(self, mask_for_image):
        self.images = []
        self.calls = []
        self.mask_for_image = mask_for_image

    def set_image(self, image):
        self.images.append(image)

    def predict(self, point_coords=None, point_labels=None, box=None,
                multimask_output=False):
        self.calls.append({"box": np.asarray(box, dtype=float)})
        mask, score = self.mask_for_image(self.images[-1])
        return mask[None], np.array([score], dtype=np.float32), None


def test_zoom_path_maps_masks_back_to_frame_coordinates():
    # frame 100x100, ROI (40,40,10,10): pad=max(16, 0.5*10)=16 ->
    # crop box (24,24,66,66) = 42x42, Lanczos x4 -> 168x168, scale 4.0
    def mask_for_image(image):
        assert image.shape == (168, 168, 3)
        mask = np.zeros((168, 168), dtype=bool)
        mask[68:100, 72:96] = True
        return mask, 0.9

    predictor = FakeZoomPredictor(mask_for_image)
    gen = MotionGuidedSAM2(predictor, device="cpu",
                           upscaler=LanczosUpscaler(scale=4),
                           center_point=False)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    out = gen.generate_from_rois(frame, [(40, 40, 10, 10)])

    assert len(predictor.images) == 1
    # prompt box = original ROI mapped into upscaled crop coordinates
    assert predictor.calls[0]["box"].reshape(-1).tolist() == [64, 64, 104, 104]
    assert len(out) == 1
    rec = out[0]
    # hires component 32x24 at x4 -> frame-space 8x6 at offset (42,41)
    assert rec["bbox"] == [42, 41, 6, 8]
    assert rec["area"] == 48
    assert rec["segmentation"].shape == (100, 100)
    assert rec["segmentation"][41:49, 42:48].all()
    assert rec["segmentation"].sum() == 48
    assert rec["segmentation_hires"].shape == (168, 168)
    assert rec["segmentation_hires"].sum() == 32 * 24
    assert rec["zoom"]["crop"] == [24, 24, 66, 66]
    assert rec["zoom"]["scale"] == [4.0, 4.0]


class FakeBatchZoomPredictor:
    """Batch-capable predictor: set_image_batch + predict_batch."""

    def __init__(self, mask_for_image):
        self.image_batches = []
        self.batch_calls = []
        self.mask_for_image = mask_for_image

    def set_image_batch(self, images):
        self.image_batches.append(images)

    def predict_batch(self, point_coords_batch=None, point_labels_batch=None,
                      box_batch=None, multimask_output=False):
        self.batch_calls.append({"box_batch": box_batch})
        masks, ious = [], []
        for image in self.image_batches[-1]:
            mask, score = self.mask_for_image(image)
            masks.append(mask[None])
            ious.append(np.array([score], dtype=np.float32))
        return masks, ious, None


def test_zoom_path_batches_crop_encodes_when_supported():
    # ROI (40,40,10,10) -> 168x168 crop; ROI (10,60,8,8) -> crop box
    # (0,44,34,84) = 34x40 -> x4 = 136x160
    def mask_for_image(image):
        mask = np.zeros(image.shape[:2], dtype=bool)
        if image.shape[0] == 168:
            mask[68:100, 72:96] = True
            return mask, 0.9
        mask[68:92, 44:68] = True
        return mask, 0.7

    predictor = FakeBatchZoomPredictor(mask_for_image)
    gen = MotionGuidedSAM2(predictor, device="cpu",
                           upscaler=LanczosUpscaler(scale=4),
                           center_point=False)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    out = gen.generate_from_rois(frame, [(40, 40, 10, 10), (10, 60, 8, 8)])

    assert len(predictor.image_batches) == 1        # one batched encode
    assert len(predictor.image_batches[0]) == 2
    assert len(predictor.batch_calls) == 1          # one kind (box only)
    assert len(predictor.batch_calls[0]["box_batch"]) == 2
    assert [r["bbox"] for r in out] == [[42, 41, 6, 8], [11, 61, 6, 6]]
    assert [round(r["predicted_iou"], 6) for r in out] == [0.9, 0.7]
    assert out[1]["zoom"]["crop"] == [0, 44, 34, 84]
