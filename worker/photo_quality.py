"""Sharpness and brightness of the guests in a finished photo.

The background is replaced, so only pixels inside the matte count. Sharpness is
the width of the clearest edges on the guests, measured at print size: it does
not depend on contrast, clothing or how large the group is.
"""

PRINT_EDGE = 1800
SOFT_LIMIT = 0.27
MIN_EDGES = 200


def edge_steepness(np, luma, inside, axis: int):
    """Share of an edge's contrast crossed within one pixel, for its clearest edges."""
    if axis == 0:
        luma, inside = luma.T, inside.T
    reach = 5
    # Averaging along the edge removes sensor noise, which would look like detail.
    luma = (luma[:-4] + luma[1:-3] + luma[2:-2] + luma[3:-1] + luma[4:]) / 5
    inside = inside[2:-2]
    step = np.abs(np.diff(luma, axis=1))
    windows = np.stack([step[:, i:step.shape[1] - 2 * reach + 1 + i] for i in range(2 * reach)])
    steepest = windows.max(axis=0)
    # Only windows centred on their edge: a window ending inside a wide edge
    # sees part of its contrast and would call a blurred edge steep.
    centred = windows[reach - 2:reach + 2].max(axis=0) >= steepest
    contrast = np.abs(luma[:, 2 * reach:] - luma[:, :-2 * reach])
    valid = inside[:, 2 * reach:] & inside[:, :-2 * reach] & centred & (contrast > 40)
    if int(valid.sum()) < MIN_EDGES:
        return None
    return float(np.percentile(np.minimum(steepest[valid] / contrast[valid], 1), 80))


def measure(np, Image, rgb, alpha) -> dict:
    height, width = alpha.shape
    scale = min(1.0, PRINT_EDGE / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    luma = np.asarray(Image.fromarray(rgb).convert("L").resize(size, Image.Resampling.BOX), dtype=np.float32)
    inside = np.asarray(Image.fromarray(alpha).resize(size, Image.Resampling.BOX)) > 250
    if int(inside.sum()) < 2000:
        return {}
    result = {"brightness": round(float(luma[inside].mean()))}
    # Motion softens only the edges across its direction, so the worse axis counts.
    values = [value for value in (edge_steepness(np, luma, inside, axis) for axis in (0, 1)) if value is not None]
    if values:
        result["sharpness"] = round(min(values), 3)
        result["soft"] = result["sharpness"] < SOFT_LIMIT
    return result
