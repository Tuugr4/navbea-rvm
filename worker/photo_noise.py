"""Remove visible sensor grain from the guests of a finished photo.

The strength follows the grain measured in the photo itself. A clean photo is
returned untouched; a grainy one keeps every edge that rises above its grain.
"""
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

PRINT_EDGE = 1800
VISIBLE = 1.4      # grain in levels, at print size, below which nobody sees it
STRENGTH = 0.85    # part of the grain removed; a trace keeps skin natural
TILE = 384
SHRINK = 3
CHROMA_RADIUS = 2  # on the shrunk planes, about 7 photo pixels


def window(np, plane, radius: int):
    """Mean over a small square window; direct sums, because running sums lose float32 precision."""
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        wide = np.pad(plane, pad, mode="edge")
        length = plane.shape[axis]
        at = lambda shift: wide[shift:shift + length] if axis == 0 else wide[:, shift:shift + length]
        total = at(0) + at(1)
        for shift in range(2, 2 * radius + 1):
            total += at(shift)
        total *= 1 / (2 * radius + 1)
        plane = total
    return plane


def mean3(np, plane): return window(np, plane, 1)
def mean5(np, plane): return window(np, plane, 2)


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
    # Colour grain is coarse, so its fit is measured on SHRINK times smaller planes.
    margin = 2 * (2 * CHROMA_RADIUS + 1) * SHRINK // 2 + SHRINK
    margin += -margin % SHRINK

    def tile(corner):
        y, x = corner
        y1, x1 = min(y + TILE, bottom), min(x + TILE, right)
        cover = alpha[y:y1, x:x1]
        if not cover.any():
            return
        ya, xa, yb, xb = max(0, y - margin), max(0, x - margin), min(height, y1 + margin), min(width, x1 + margin)
        part = rgb[ya:yb, xa:xb].astype(np.float32)
        luma = luma_of(part)
        mean = mean5(np, luma)
        variance = mean5(np, (luma - mean) ** 2)
        keep = np.clip(1 - 1.6 * sigma * sigma / np.maximum(variance, 1e-3), 0, 1)
        smooth = mean5(np, keep) * luma + mean5(np, mean * (1 - keep))
        # Colour never carries detail that brightness lacks: predict it from the brightness around it.
        size = (xb - xa, yb - ya)
        shrink = lambda plane: np.asarray(Image.fromarray(plane).reduce(SHRINK))
        grow = lambda plane: np.asarray(Image.fromarray(plane).resize(size, Image.Resampling.BILINEAR, box=(0, 0, size[0] / SHRINK, size[1] / SHRINK)))
        local = lambda plane: mean5(np, plane)
        wide = shrink(luma)
        level = local(wide)
        spread = local(shrink(luma * luma)) - level * level + 4 * sigma * sigma
        guided, difference, largest = [], [], None
        for channel in (0, 2):
            chroma = part[..., channel] - luma
            average = local(shrink(chroma))
            slope = (local(shrink(chroma * luma)) - average * level) / spread
            guess = grow(local(slope)) * smooth + grow(local(average - slope * level))
            guided.append(guess); difference.append(chroma - guess)
        # Green follows from the other two, because the brightness weights add up to one.
        largest = np.maximum(np.maximum(np.abs(difference[0]), np.abs(difference[1])), np.abs(difference[0] * (.299 / .587) + difference[1] * (.114 / .587)))
        # Real colour edges differ from the guided guess by more than grain does.
        blend = np.clip((mean3(np, largest) - 1.5 * sigma) / (2 * sigma), 0, 1)
        red, blue = (guess + off * blend for guess, off in zip(guided, difference))
        inner = (slice(y - ya, y1 - ya), slice(x - xa, x1 - xa))
        result = np.stack([red, -(red * .299 + blue * .114) / .587, blue], axis=2)[inner] + smooth[inner][..., None]
        source = part[inner]
        result = source + (result - source) * STRENGTH
        output[y:y1, x:x1] = np.where(cover[..., None] > 0, np.clip(result + .5, 0, 255).astype(np.uint8), rgb[y:y1, x:x1])

    with ThreadPoolExecutor(max(1, threads)) as pool:
        list(pool.map(tile, [(y, x) for y in range(top, bottom, TILE) for x in range(left, right, TILE)]))
    report["cleaned"] = True
    return output, report
