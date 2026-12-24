"""Remove visible sensor grain from the guests of a finished photo.

The strength follows the grain measured in the photo itself. A clean photo is
returned untouched; a grainy one keeps every edge that rises above its grain.
"""
from concurrent.futures import ThreadPoolExecutor

PRINT_EDGE = 1800
VISIBLE = 1.4      # grain in levels, at print size, below which nobody sees it
STRENGTH = 0.85    # part of the grain removed; a trace keeps skin natural
TILE = 512


def box(np, image, radius: int):
    """Mean over a square window; float64 sums keep small variances exact."""
    size = 2 * radius + 1
    for axis in (0, 1):
        pad = [(0, 0)] * image.ndim
        pad[axis] = (radius + 1, radius)
        total = np.cumsum(np.pad(image, pad, mode="edge"), axis=axis, dtype=np.float64)
        upper = [slice(None)] * image.ndim
        lower = [slice(None)] * image.ndim
        upper[axis], lower[axis] = slice(size, None), slice(None, -size)
        image = ((total[tuple(upper)] - total[tuple(lower)]) / size).astype(np.float32)
    return image


def grain(np, plane, inside) -> float:
    """Standard deviation of the grain, from the smoothest patches of the guests."""
    high = plane[1:-1, 1:-1] * 4 - 2 * (plane[:-2, 1:-1] + plane[2:, 1:-1] + plane[1:-1, :-2] + plane[1:-1, 2:]) + plane[:-2, :-2] + plane[:-2, 2:] + plane[2:, :-2] + plane[2:, 2:]
    rows, columns = high.shape[0] // 16, high.shape[1] // 16
    if not rows or not columns:
        return 0.0
    blocks = lambda value: value[:rows * 16, :columns * 16].reshape(rows, 16, columns, 16)
    full = blocks(inside[1:-1, 1:-1]).all(axis=(1, 3))
    if int(full.sum()) < 12:
        return 0.0
    return float(np.sqrt(np.percentile((blocks(high) ** 2).mean(axis=(1, 3))[full], 25))) / 6


def clean(np, rgb, alpha, threads: int = 4):
    """Return ``(rgb, report)``; ``rgb`` is the same array when nothing was done."""
    height, width = alpha.shape
    rows, columns = np.flatnonzero((alpha > 0).any(axis=1)), np.flatnonzero((alpha > 0).any(axis=0))
    if not len(rows):
        return rgb, {}
    top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
    step = max(1, (bottom - top) // 1200)
    luma_of = lambda part: part @ np.array([.299, .587, .114], dtype=np.float32)
    strips = [slice(y, min(y + 96, bottom)) for y in range(top, bottom, 96 * step)]
    values = [grain(np, luma_of(rgb[strip, left:right].astype(np.float32)), alpha[strip, left:right] > 250) for strip in strips]
    values = [value for value in values if value > 0]
    sigma = float(np.median(values)) if values else 0.0
    report = {"grain": round(sigma, 1)}
    if sigma * min(1.0, PRINT_EDGE / max(width, height)) < VISIBLE:
        return rgb, report
    output = rgb.copy()
    # Camera JPEGs smear grain over neighbouring pixels, so windows are a bit wider.
    luma_radius, chroma_radius = 2, 6
    margin = 2 * chroma_radius + 2

    def tile(corner):
        y, x = corner
        y1, x1 = min(y + TILE, bottom), min(x + TILE, right)
        cover = alpha[y:y1, x:x1]
        if not cover.any():
            return
        ya, xa, yb, xb = max(0, y - margin), max(0, x - margin), min(height, y1 + margin), min(width, x1 + margin)
        part = rgb[ya:yb, xa:xb].astype(np.float32)
        luma = luma_of(part)
        mean = box(np, luma, luma_radius)
        variance = box(np, luma * luma, luma_radius) - mean * mean
        keep = np.clip(1 - 1.6 * sigma * sigma / np.maximum(variance, 1e-3), 0, 1)
        smooth = box(np, keep, luma_radius) * luma + box(np, mean * (1 - keep), luma_radius)
        # Colour grain is coarser and never carries detail that brightness lacks.
        chroma = part - luma[..., None]
        wide = box(np, luma, chroma_radius)
        spread = box(np, luma * luma, chroma_radius) - wide * wide + 4 * sigma * sigma
        average = box(np, chroma, chroma_radius)
        slope = (box(np, chroma * luma[..., None], chroma_radius) - average * wide[..., None]) / spread[..., None]
        guided = box(np, slope, chroma_radius) * smooth[..., None] + box(np, average - slope * wide[..., None], chroma_radius)
        # Real colour edges differ from the guided guess by more than grain does.
        difference = chroma - guided
        real = box(np, np.abs(difference).max(axis=2), 1)[..., None]
        blend = np.clip((real - 1.5 * sigma) / (2 * sigma), 0, 1)
        result = smooth[..., None] + guided + difference * blend
        result = part + (result - part) * STRENGTH
        inner = (slice(y - ya, y1 - ya), slice(x - xa, x1 - xa))
        output[y:y1, x:x1] = np.where(cover[..., None] > 0, np.clip(result[inner] + .5, 0, 255).astype(np.uint8), rgb[y:y1, x:x1])

    with ThreadPoolExecutor(max(1, threads)) as pool:
        list(pool.map(tile, [(y, x) for y in range(top, bottom, TILE) for x in range(left, right, TILE)]))
    report["cleaned"] = True
    return output, report
