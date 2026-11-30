"""Object mask from a point (and box) prompt with SAM 2.1 via transformers."""

from __future__ import annotations

import numpy as np


class Segmenter:
    def __init__(self, model_id: str = "facebook/sam2.1-hiera-small", device: str | None = None):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(self.device).eval()

    def _predict(self, image_rgb: np.ndarray, point_px: np.ndarray | None,
                 box_px: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """SAM's three candidate masks (3, H, W) and their predicted IoU scores."""
        kw = {}
        if point_px is not None:
            kw = {"input_points": [[[[float(point_px[0]), float(point_px[1])]]]], "input_labels": [[[1]]]}
        if box_px is not None:
            kw["input_boxes"] = [[[float(v) for v in box_px]]]
        inputs = self.processor(images=image_rgb, return_tensors="pt", **kw).to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inputs, multimask_output=True)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]  # (1, 3, H, W)
        return masks[0].numpy().astype(bool), out.iou_scores[0, 0].float().cpu().numpy()

    def mask(self, image_rgb: np.ndarray, point_px: np.ndarray, box_px: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """(H, W) bool mask of the object under `point_px` (and in `box_px`), and SAM's predicted IoU score."""
        masks, scores = self._predict(image_rgb, point_px, box_px)
        if box_px is None:
            i = int(np.argmax(scores))
            return masks[i], float(scores[i])
        # With a box, also ask for the box alone: the point (often the box centre) can miss a curved or
        # hollow object and pick out the table inside it. Prefer masks that stay inside the (slightly grown)
        # box, then ones that fill the box as the object does; the larger outputs are often the table.
        m2, s2 = self._predict(image_rgb, None, box_px)
        masks, scores = np.concatenate([masks, m2]), np.concatenate([scores, s2])
        x1, y1, x2, y2 = box_px
        pad = 0.15 * max(x2 - x1, y2 - y1)
        inside = np.zeros_like(masks[0])
        inside[int(max(0, y1 - pad)): int(y2 + pad) + 1, int(max(0, x1 - pad)): int(x2 + pad) + 1] = True
        rank = []
        for m, s in zip(masks, scores):
            if (m & inside).sum() <= 0.9 * max(m.sum(), 1):
                rank.append(s - 1.0)
                continue
            ys, xs = np.nonzero(m)
            if not len(xs):
                rank.append(s - 1.0)
                continue
            bx = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            iw = max(0.0, min(bx[2], x2) - max(bx[0], x1))
            ih = max(0.0, min(bx[3], y2) - max(bx[1], y1))
            union = (bx[2] - bx[0]) * (bx[3] - bx[1]) + (x2 - x1) * (y2 - y1) - iw * ih
            rank.append(iw * ih / max(union, 1e-6) + 0.5 * s)
        i = int(np.argmax(rank))
        return masks[i], float(scores[i])
