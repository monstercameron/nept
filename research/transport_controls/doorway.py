"""Spatial and temporal light leakage diagnostics for the two-room benchmark.

Use only on untimed quality frames. The runner already has the necessary
case, prediction, reference, and optional independent path-traced image.
"""
import numpy as np


def zones(z, valid):
    """Split by position, independent of light intensity and model output."""
    z = np.asarray(z)
    valid = np.asarray(valid, dtype=bool)
    if z.shape != valid.shape or not np.isfinite(z[valid]).all():
        raise ValueError("Expected aligned, finite depth and visibility mask")
    # Exclude the separating wall and the opening itself from the room means.
    return {"front": valid & (z < 4/9 - 1e-6),
            "rear": valid & (z > 5/9 + 1e-6)}


def luma(rgb):
    return rgb @ np.array([.2126, .7152, .0722])


def display(rgb):
    positive = np.maximum(0., rgb)
    return np.rint(255 * (positive / (1 + positive)) ** (1/2.2))


def score(rgb, ref, masks, previous=None):
    """Compare linear non-emitter RGB in each room separately.

    previous is the signed linear RGB error image of the preceding frame.
    A change in that error measures flicker or lag beyond true scene motion.
    A null denominator is reported explicitly, with absolute errors retained.
    """
    rgb, ref = (np.asarray(x, dtype=np.float64) for x in (rgb, ref))
    if rgb.shape != ref.shape or rgb.shape[-1] != 3:
        raise ValueError("Expected aligned RGB images")
    error = rgb - ref
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite illumination")
    if previous is not None and previous.shape != rgb.shape:
        raise ValueError("Previous error must match the current image")
    result = {}
    for label, mask in masks.items():
        if not np.any(mask):
            raise ValueError(f"No visible pixels in {label}")
        pred, target, diff = rgb[mask], ref[mask], error[mask]
        power = float(np.sqrt(np.sum(target**2)))
        brightness = float(luma(target).mean())
        delta = np.abs(display(pred) - display(target))
        record = {
            "pixels": int(mask.sum()),
            "target_Y": brightness,
            "bias_Y": float(luma(diff).mean()),
            "relative_rgb_pct": float(100 * np.sqrt(np.sum(diff**2)) / power) if power else None,
            "mean_levels": float(delta.mean()),
            "p95_max_channel_levels": float(np.quantile(delta.max(-1), .95)),
            "negative_pixels": int((pred < 0).any(-1).sum()),
        }
        if previous is not None:
            change = diff - previous[mask]
            record["temporal_rms_Y"] = float(np.sqrt(np.mean(luma(change)**2)))
        result[label] = record
    return result


class Doorway:
    """Adapter for the grid-aligned patch solver. No CUDA work is timed here."""
    def __init__(self, case):
        if case.layout != "doorway":
            raise ValueError("This split applies only to the fixed doorway layout")
        scene = case.scene
        depth = scene.room.pos[:, 2][scene.base.long()]
        self.masks = zones(depth.cpu().numpy(), case.mask.cpu().numpy())
        self.view = case.view.cpu().numpy()
        self.previous_frame = None
        self.previous = None

    def measure(self, frame, prediction, reference, pt=None):
        """Pass independent PT linear RGB, if available. Use one instance per method."""
        pred = prediction[0].detach().cpu().numpy()[self.view]
        ref = reference[0].detach().cpu().numpy()[self.view]
        prior = self.previous if self.previous_frame == frame - 1 else None
        result = {"discrete": score(pred, ref, self.masks, prior)}
        self.previous_frame = frame
        self.previous = pred - ref
        if pt is not None:
            independent = pt.detach().cpu().numpy()
            result["path_traced"] = score(pred, independent, self.masks)
            result["discretization"] = score(ref, independent, self.masks)
        return result
