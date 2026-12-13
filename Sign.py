"""Revised 36-feature submission, with 19 extra shape features.

Run this file for grading. The original training-only section is retained
as comments; the trained Parameters.npz file is used for inference.
"""
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MODE = "test"
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PARAMETERS = os.path.join(CODE_DIR, "Parameters.npz")
TEST_DIR = os.path.normpath(os.path.join(CODE_DIR, "..", "TestImages"))
TRAIN_DIR = os.path.normpath(os.path.join(CODE_DIR, "..", "TrainingImages"))
NAMES = ("Plus", "Multiply", "Circle", "Triangle", "Square", "Diamond",
         "Star", "Front", "Right", "Left")
LABEL = re.compile(r"([0-9]+)_([0-9]+)\.png", re.IGNORECASE)
GRID, INK_SPAN = 19, 17
FEATURES, HIDDEN = 55, 64
VERSION = "group-model-v1-grid19-pool36-shape19"
KERNELS = np.array([
    [[-1, -1, -1],
     [ 0,  0,  0],
     [ 1,  1,  1]],
    [[-1,  0,  1],
     [-1,  0,  1],
     [-1,  0,  1]],
    [[ 1,  0,  0],
     [ 0,  1,  0],
     [ 0,  0,  1]],
    [[ 0,  0,  1],
     [ 0,  1,  0],
     [ 1,  0,  0]]
], dtype=float)


def binary_ink(image):
    """Composite onto white, then use the midpoint of the grayscale range."""
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    gray = np.asarray(Image.alpha_composite(white, rgba).convert("L"))
    low, high = int(gray.min()), int(gray.max())
    if high - low < 12:
        raise ValueError("blank or too little contrast to locate a sign")
    return gray < (low + high) / 2


def ink_groups(mask):
    """Group horizontal runs that overlap or touch diagonally in adjacent rows."""
    changes = np.diff(np.pad(mask.view(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.where(changes == 1)
    ends = np.where(changes == -1)[1]  # exclusive
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    # Runs are already sorted by row, then by x. Each scan restarts at the
    # first plausible neighbor in the previous row.
    first = np.searchsorted(rows, np.arange(mask.shape[0] + 1))
    for y in range(1, mask.shape[0]):
        previous = first[y - 1]
        for i in range(first[y], first[y + 1]):
            while previous < first[y] and ends[previous] < starts[i]:
                previous += 1
            j = previous
            while j < first[y] and starts[j] <= ends[i]:
                parents[root(j)] = root(i)
                j += 1

    groups = {}
    for i, (y, x0, x1) in enumerate(zip(rows, starts, ends)):
        groups.setdefault(root(i), []).append((int(y), int(x0), int(x1)))
    return list(groups.values())


def describe_group(runs):
    x0 = min(r[1] for r in runs)
    x1 = max(r[2] for r in runs)
    y0, y1 = runs[0][0], runs[-1][0] + 1
    area = sum(end - start for _, start, end in runs)
    return area, (x0, y0, x1, y1)


def clean_ink(mask):
    """Discard only small, compact, remote components relative to the main one."""
    box = Image.fromarray(mask).getbbox()
    if box is None:
        raise ValueError("blank image")
    x0, y0, x1, y1 = box
    cropped = mask[y0:y1, x0:x1].copy()
    groups = ink_groups(cropped)
    if len(groups) == 1:
        return cropped, 1
    stats = [describe_group(g) for g in groups]
    main_area, (left, top, right, bottom) = max(stats)
    span = max(right - left, bottom - top)
    substantial = 0
    for runs, (area, (x0, y0, x1, y1)) in zip(groups, stats):
        width, height = x1 - x0, y1 - y0
        gap = np.hypot(max(0, left - x1, x0 - right), max(0, top - y1, y0 - bottom))
        small = area <= max(3, .16 * main_area) and max(width, height) <= max(2, .16 * span)
        compact = min(width, height) >= .55 * max(width, height) and area >= .42 * width * height
        if small and compact and gap > max(1, .055 * span):
            for y, start, end in runs:
                cropped[y, start:end] = False
        elif area >= max(1, .012 * main_area) or max(width, height) > max(4, .07 * span):
            substantial += 1
    x0, y0, x1, y1 = Image.fromarray(cropped).getbbox()
    return cropped[y0:y1, x0:x1], substantial


def resize_axis(mask, length, axis):
    """Max-pool every input pixel when shrinking, replicate when enlarging."""
    old = mask.shape[axis]
    if old > length:
        starts = np.arange(length) * old // length
        return np.maximum.reduceat(mask, starts, axis=axis)
    indices = np.minimum(((np.arange(length) + .5) * old / length).astype(int), old - 1)
    return np.take(mask, indices, axis=axis)


def preprocess(image):
    ink, components = clean_ink(binary_ink(image))
    h, w = ink.shape
    factor = INK_SPAN / max(h, w)
    height, width = max(1, round(h * factor)), max(1, round(w * factor))
    resized = resize_axis(resize_axis(ink, height, 0), width, 1)
    grid = np.zeros((GRID, GRID), dtype=bool)
    top, left = (GRID - height) // 2, (GRID - width) // 2
    grid[top:top + height, left:left + width] = resized
    return grid, components


def junction_features(grid):
    """Look for four arms on square rings centered on actual foreground pixels."""
    y, x = np.nonzero(grid)
    padded = np.pad(grid, 6)
    strongest, alignment = 0., 0.
    for radius in (2, 3, 5):
        # Walk clockwise around the perimeter, visiting each position once.
        step = np.arange(-radius, radius)
        side = np.full_like(step, radius)
        dx = np.r_[step, side, -step, -side]
        dy = np.r_[-side, step, side, -step]
        ring = padded[y[:, None] + 6 + dy, x[:, None] + 6 + dx]
        starts = ring & ~np.roll(ring, 1, axis=1)
        keep = starts.sum(axis=1) == 4
        if not keep.any():
            continue
        begin = np.where(starts[keep])[1].reshape(-1, 4)
        end = np.where((ring & ~np.roll(ring, -1, axis=1))[keep])[1].reshape(-1, 4)
        # Pair each start with the next end, including wraparound at index 0.
        widths = ((end[:, None, :] - begin[:, :, None]) % len(dx)).min(axis=2)
        mid = (begin + widths // 2) % len(dx)
        angles = np.arctan2(dy[mid], dx[mid])
        opposite = angles[:, :2] - angles[:, 2:]
        # Both pairs should extend in opposite directions across the center.
        mismatch = np.max(np.abs(np.pi - np.arccos(np.clip(np.cos(opposite), -1, 1))), axis=1)
        quality = np.maximum(0, 1 - mismatch / np.deg2rad(40))
        best = int(quality.argmax())
        if quality[best] > strongest:
            strongest = quality[best]
            alignment = strongest * np.cos(4 * angles[best]).mean()
    return strongest, alignment


def extract_features(grid):
    """36 pooled filter responses + 16 ink densities + 3 shape measurements."""
    ink = grid.astype(float)
    windows = np.lib.stride_tricks.sliding_window_view(ink, (3, 3))
    responses = np.maximum(np.einsum("ijxy,kxy->kij", windows, KERNELS), 0)
    # Keep the submitted model's four filters and its 3x3 max-pooling regions.
    edges = np.arange(4) * (GRID - 2) // 3
    pooled = [
        responses[:, edges[y]:edges[y + 1], edges[x]:edges[x + 1]].max(axis=(1, 2))
        for y in range(3) for x in range(3)
    ]
    rows, cols = np.nonzero(grid)
    h, w = int(np.ptp(rows)) + 1, int(np.ptp(cols)) + 1
    cell = ((rows - rows.min()) * 4 // h) * 4 + (cols - cols.min()) * 4 // w
    density = np.bincount(cell, minlength=16) / len(rows)
    return np.r_[np.asarray(pooled).T.ravel(), density, np.log(w / h),
                 junction_features(grid)]


def forward(inputs, model):
    hidden = np.maximum(0, inputs @ model["W1"] + model["b1"])
    logits = hidden @ model["W2"] + model["b2"]
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return hidden, exp_scores / exp_scores.sum(axis=1, keepdims=True)


def model_scores(features, model):
    inputs = (np.atleast_2d(features) - model["mean"]) / model["scale"]
    return forward(inputs, model)[1]


def load_model(path=PARAMETERS):
    shapes = {"W1": (FEATURES, HIDDEN), "b1": (HIDDEN,), "W2": (HIDDEN, 10),
              "b2": (10,), "mean": (FEATURES,), "scale": (FEATURES,)}
    if not os.path.isfile(path):
        raise ValueError(f"missing parameter file: {path}")
    try:
        with np.load(path, allow_pickle=False) as saved:
            if saved["version"].item() != VERSION or saved["names"].tolist() != list(NAMES):
                raise ValueError("feature version or class mapping differs")
            model = {}
            for key, shape in shapes.items():
                value = saved[key]
                if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
                    raise ValueError(f"invalid {key}: expected finite floating-point array {shape}")
                model[key] = value
            if np.any(model["scale"] <= 0):
                raise ValueError("normalization scales must be positive")
    except Exception as error:
        # Includes invalid ZIP headers/CRC and missing archive keys.
        raise ValueError(f"incompatible parameter file {path}: {error}") from error
    return model


def predict_image(image, model):
    grid, components = preprocess(image)
    features = extract_features(grid)
    scores = model_scores(features, model)[0]
    predicted = int(scores.argmax())
    warning = ""
    if predicted in (0, 1) and components > 1:
        warning = "Separated ink detected. Check that both strokes actually cross."
    elif predicted in (0, 1) and features[-2] < .40:
        warning = "No clear four-arm crossing found. Check the drawing."
    elif components > 1:
        warning = "The drawing contains separate strokes. Check the joins and the predicted class."
    elif scores[predicted] < .55:
        warning = "The leading model score is low."

    # Resolve close shape predictions; allow a strong square outline against Circle.
    shape_ids = np.array([2, 4, 5])
    if predicted in (2, 4, 5) and components == 1:
        shape_scores = scores[shape_ids]
        best_two = np.sort(shape_scores)[-2:]
        close_shape = best_two[0] >= 0.20 and best_two[1] - best_two[0] <= 0.25
        if close_shape or predicted == 2:
            rows, cols = np.nonzero(grid)
            angles = np.arange(16) * np.pi / 16
            axes = np.array([np.cos(angles), np.sin(angles)])
            x = cols / max(int(np.ptp(cols)), 1)
            y = rows / max(int(np.ptp(rows)), 1)
            widths = np.ptp(np.column_stack((x, y)) @ axes, axis=0)
            widths /= max(widths.mean(), 1e-6)

            angles = angles - np.deg2rad(np.arange(-15, 16, 5))[:, None]
            cosine, sine = np.abs(np.cos(angles)), np.abs(np.sin(angles))
            square = cosine + sine
            diamond = np.maximum(cosine, sine)
            square /= square.mean(axis=1, keepdims=True)
            diamond /= diamond.mean(axis=1, keepdims=True)
            errors = np.array([
                np.mean((widths - 1) ** 2),
                np.min(np.mean((square - widths) ** 2, axis=1)),
                np.min(np.mean((diamond - widths) ** 2, axis=1)),
            ])
            first, second = np.argsort(errors)[:2]
            candidate = int(shape_ids[first])
            close_correction = (close_shape and candidate != predicted
                                and scores[candidate] >= 0.20
                                and errors[first] <= 0.65 * errors[second])
            strong_square_outline = (predicted == 2 and candidate == 4
                                     and errors[first] <= 0.50 * errors[second]
                                     and errors[first] <= 0.006)
            if close_correction or strong_square_outline:
                predicted = candidate
                warning = "Shape prediction resolved using the image outline."

    return predicted, scores, warning


def test(directory=TEST_DIR):
    try:
        model = load_model()
        names = sorted(os.listdir(directory), key=str.casefold)
    except (OSError, ValueError) as error:
        print(f"Testing error: {error}")
        return False

    passed = failed = 0
    print(f"Images: {directory}")
    for name in names:
        path = os.path.join(directory, name)
        if not name.lower().endswith(".png") or not os.path.isfile(path):
            continue
        match = LABEL.fullmatch(name)
        label_text = (match[1].lstrip("0") or "0") if match else ""
        expected = int(label_text) if len(label_text) == 1 else None
        try:
            with Image.open(path) as image:
                predicted, scores, warning = predict_image(image, model)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            if expected is None:
                print(f"\n{name} | Skipped (ungraded) | {error}")
            else:
                failed += 1
                print(f"\n{name} | Predicted: unavailable | Expected: {expected} {NAMES[expected]} | Failed | {error}")
            continue
        result = f"\n{name} | Predicted: {predicted} {NAMES[predicted]}"
        if expected is None:
            result += " | Ungraded"
            if match:
                result += " (class number outside 0-9)"
        else:
            correct = expected == predicted
            passed += int(correct)
            failed += int(not correct)
            result += f" | Expected: {expected} {NAMES[expected]} | {'Passed' if correct else 'Failed'}"
        print(result)
        print("  Model scores:")
        for index in np.argsort(-scores, kind="stable"):
            score = scores[index] * 100
            value = "<0.01%" if 0 < score < .01 else f"{score:.2f}%"
            print(f"    {index} {NAMES[index]:9s} {value}")
        if warning:
            print(f"  Note: {warning}")
    print(f"\nTotal graded images={passed + failed}  Passed={passed}  Failed={failed}")
    return True


# -------------------- Training only (commented out) --------------------

# def sign_paths(label, rng):
#     """Pen paths in drawing coordinates. Split crosses at their common joint."""
#     uniform = rng.uniform
#     if label in (0, 1):
#         joint = np.array([uniform(-.26, .26), uniform(-.26, .26)])
#         base_angles = (0, 90) if label == 0 else (45, 135)
#         paths = []
#         for angle in base_angles:
#             angle = np.deg2rad(angle + uniform(-3, 3))
#             direction = np.array([np.cos(angle), np.sin(angle)])
#             lengths = uniform(.14, 1.0, 2)
#             paths.append([joint - lengths[0] * direction, joint, joint + lengths[1] * direction])
#         return paths
#     if label == 2:
#         phase = np.linspace(0, 2 * np.pi, 49)
#         radius = 1 + uniform(-.07, .07) * np.cos(3 * phase + uniform(0, 6))
#         return [np.column_stack([radius * np.cos(phase), radius * np.sin(phase)])]
#     if label in (3, 4, 5):
#         if label == 3:
#             points = [[uniform(-.65, .65), -1], [1, 1], [-1, 1]]
#         elif label == 4:
#             points = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
#         else:
#             points = [[0, -1], [1, 0], [0, 1], [-1, 0]]
#         points = np.asarray(points) + uniform(-.10, .10, (len(points), 2))
#         return [np.vstack([points, points[0]])]
#     if label == 6:
#         joint = [uniform(-.18, .18), uniform(-.25, .28)]
#         return [[[uniform(-.19, .19), -1], joint, [-1, uniform(.66, 1)]],
#                 [joint, [1, uniform(.66, 1)]]]

#     # Start with a right-pointing head. Transform the entire drawing together
#     # to make Front or Left. All three classes can have straight or bent tails.
#     head_length = uniform(.20, .72)
#     head_width = head_length * uniform(.55, 1.45)
#     tip = [1., 0.]
#     head = np.array([[1 - head_length, -head_width], tip,
#                      [1 - head_length * uniform(.75, 1.2), head_width * uniform(.75, 1.2)]])
#     bend = uniform(-1, -.05)
#     rise = 0 if rng.random() < (.63 if label == 7 else .23) else uniform(.25, 1.8)
#     if rng.random() < .18:
#         rise = -rise
#     tail = np.array([[bend + uniform(-.28, .28), rise], [bend, 0], tip])
#     if rise == 0:
#         tail = np.array([[-1., uniform(-.11, .11)], tip])
#     # Occasionally the shaft stops just short of the arrowhead.
#     if rng.random() < .12:
#         tail[-1, 0] -= uniform(.035, .12)
#     if label == 7:
#         return [p[:, [1, 0]] * [1, -1] for p in (tail, head)]
#     if label == 9:
#         return [p * [-1, 1] for p in (tail, head)]
#     return [tail, head]


# def loose_circle(rng):
#     """Draw an oval with a small gap or a pen stroke that overruns the join."""
#     direction = rng.choice([-1, 1])
#     start = rng.uniform(0, 2 * np.pi)
#     near_loop = rng.uniform(.82, .98) * 2 * np.pi
#     phase = np.linspace(0, near_loop, 52)
#     angle = start + direction * phase
#     asymmetry = rng.uniform(-.10, .10)
#     radius = 1 + asymmetry * np.cos(3 * angle + start)
#     points = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
#     if rng.random() < .72:
#         tail = np.linspace(0, 1, 14)[1:]
#         tail_angle = angle[-1] + direction * rng.uniform(.42, 1.35) * tail
#         tail_radius = radius[-1] + rng.uniform(.18, .66) * tail ** 1.35
#         points = np.vstack([points, np.column_stack([tail_radius * np.cos(tail_angle),
#                                                      tail_radius * np.sin(tail_angle)])])
#     return [points]


# def spiral_circle(rng):
#     """Draw a near-complete loop with a short inward end and a curved overrun."""
#     start = rng.uniform(1.35, 2.20)
#     stop = start - rng.uniform(5.10, 5.84)
#     angle = np.linspace(start, stop, 56)
#     power = rng.uniform(.56, 1.12)
#     x, y = np.cos(angle), np.sin(angle)
#     loop = np.column_stack([np.sign(x) * abs(x) ** power, np.sign(y) * abs(y) ** power])
#     inward = np.linspace(1, 0, 11) ** 2 * rng.uniform(.10, .38)
#     loop[:len(inward)] *= 1 - inward[:, None]
#     tangent = loop[-1] - loop[-2]
#     tangent /= np.linalg.norm(tangent)
#     # Bézier controls start in the same direction and finish turning inward.
#     start_point = loop[-1]
#     control_a = start_point + tangent * rng.uniform(.42, .88)
#     control_b = np.array([rng.uniform(-.58, -.12), rng.uniform(1.06, 1.84)])
#     endpoint = control_b + [rng.uniform(.38, .87), rng.uniform(-.25, .06)]
#     t = np.linspace(0, 1, 24)[1:, None]
#     bend = ((1 - t) ** 3 * start_point + 3 * (1 - t) ** 2 * t * control_a
#             + 3 * (1 - t) * t ** 2 * control_b + t ** 3 * endpoint)
#     points = np.vstack([loop, bend])
#     if rng.random() < .35:
#         points[:, 0] *= -1
#     if rng.random() < .20:
#         points[:, 1] *= -1
#     return [points]


# def draw_training_sign(label, rng, paths=None):
#     if paths is None:
#         paths = sign_paths(label, rng)
#     paths = [np.asarray(p, dtype=float) for p in paths]
#     # Slight bows on individual segments keep their endpoints and joins fixed.
#     curved = []
#     for path in paths:
#         line = [path[0]]
#         for start, end in zip(path, path[1:]):
#             delta = end - start
#             normal = np.array([-delta[1], delta[0]])
#             bow = rng.uniform(-.10, .10) * normal
#             for t in (.25, .5, .75, 1.):
#                 line.append(start + t * delta + 4 * t * (1 - t) * bow)
#         curved.append(np.asarray(line))
#     angle_limit = 27 if label >= 7 else (19 if label in (0, 1) else 13)
#     angle = np.deg2rad(rng.uniform(-angle_limit, angle_limit))
#     rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
#     stretch = rng.uniform(-.70, .70) if label in (2, 5) else rng.uniform(-.54, .54)
#     if label in (0, 1) and rng.random() < .40:
#         stretch = rng.uniform(-1.45, 1.45)
#     # Stretch before rotation, so a flattened X remains two intersecting diagonals.
#     affine = rotation @ np.diag([np.exp(stretch / 2), np.exp(-stretch / 2)])
#     curves = [p @ affine.T for p in curved]
#     vertices = np.concatenate(curves)
#     low, high = vertices.min(axis=0), vertices.max(axis=0)
#     side = int(rng.choice([19, 28, 40, 64, 96, 160, 240]))
#     factor = side * rng.uniform(.50, .82) / max(high - low)
#     offset = side * rng.uniform(.46, .54, 2) - factor * (low + high) / 2
#     pen = max(1, round(side * rng.uniform(.004, .076)))
#     canvas = Image.new("L", (side, side), 255)
#     draw = ImageDraw.Draw(canvas)
#     for path in curves:
#         pixels = np.rint(path * factor + offset).astype(int)
#         draw.line([tuple(p) for p in pixels], fill=0, width=pen, joint="curve")
#     return canvas


# def vary_original(image, rng):
#     ink = binary_ink(image)
#     glyph = Image.fromarray(np.where(ink, 0, 255).astype("uint8"))
#     size = tuple(rng.integers(46, 86, 2))
#     glyph = glyph.resize(size, Image.Resampling.NEAREST)
#     width = int(rng.choice([-1, 0, 1]))
#     if width:
#         glyph = glyph.filter(ImageFilter.MinFilter(3) if width > 0 else ImageFilter.MaxFilter(3))
#     canvas = Image.new("L", (140, 140), 255)
#     canvas.paste(glyph, ((140 - size[0]) // 2, (140 - size[1]) // 2))
#     return canvas.rotate(rng.uniform(-11, 11), Image.Resampling.BILINEAR, fillcolor=255)


# def thin_cross(label, rng):
#     """Two ruler-like pen strokes, each extending past an off-center junction."""
#     canvas = Image.new("L", (280, 280), 255)
#     draw = ImageDraw.Draw(canvas)
#     angle = rng.uniform(-22, 22) + (45 if label == 1 else 0)
#     pen = int(rng.integers(1, 7))
#     for degrees in (angle, angle + 90):
#         radians = np.deg2rad(degrees)
#         direction = np.array([np.cos(radians), np.sin(radians)])
#         short, long = rng.uniform(9, 48), rng.uniform(75, 132)
#         if rng.random() < .5:
#             short, long = long, short
#         endpoints = np.rint([140 - short * direction, 140 + long * direction]).astype(int)
#         draw.line([tuple(p) for p in endpoints], fill=0, width=pen)
#     return canvas


# def vary_labeled_drawing(image, rng):
#     """Vary an optional labeled drawing without flattening its aspect ratio."""
#     ink, _ = clean_ink(binary_ink(image))
#     glyph = Image.fromarray(np.where(ink, 0, 255).astype("uint8"))
#     scale = rng.uniform(.45, .85) * 190 / max(glyph.size)
#     size = (max(1, round(glyph.width * scale * rng.uniform(.78, 1.24))),
#             max(1, round(glyph.height * scale)))
#     ink = np.asarray(glyph) == 0
#     scaled = resize_axis(resize_axis(ink, size[1], 0), size[0], 1)
#     glyph = Image.fromarray(np.where(scaled, 0, 255).astype("uint8"))
#     if rng.random() < .40:
#         glyph = glyph.filter(ImageFilter.MinFilter(3))
#     canvas = Image.new("L", (240, 240), 255)
#     canvas.paste(glyph, ((240 - glyph.width) // 2, (240 - glyph.height) // 2))
#     return canvas.rotate(rng.uniform(-24, 24), Image.Resampling.BILINEAR, fillcolor=255)


# def training_set(directory, seed=1206):
#     rng = np.random.default_rng(seed)
#     circle_rng = np.random.default_rng(seed + 1)
#     available = {name.lower(): name for name in os.listdir(directory)}
#     required = [f"{i}_0.png" for i in range(10)]
#     missing = [name for name in required if name not in available]
#     if missing:
#         raise ValueError("missing training originals: " + ", ".join(missing))
#     features, labels, seen = [], [], set()
#     for label, name in enumerate(required):
#         with Image.open(os.path.join(directory, available[name])) as source:
#             original = source.convert("RGBA")
#         # The original itself is always the first candidate in its class.
#         count = 0
#         candidates = 1161 if label in (0, 1) else 761
#         if label == 2:
#             candidates += 400
#         for index in range(candidates):
#             if index == 0:
#                 image = original
#             elif index <= 60:
#                 image = vary_original(original, rng)
#             elif index >= 761 and label == 2:
#                 paths = spiral_circle(circle_rng) if index % 3 else loose_circle(circle_rng)
#                 image = draw_training_sign(label, circle_rng, paths)
#             elif index >= 761:
#                 image = thin_cross(label, rng)
#             else:
#                 image = draw_training_sign(label, rng)
#             grid, _ = preprocess(image)
#             key = np.packbits(grid).tobytes()
#             if key in seen:
#                 continue  # Do not reuse an identical raster, even across labels.
#             seen.add(key)
#             features.append(extract_features(grid))
#             labels.append(label)
#             count += 1
#         print(f"Training {label} {NAMES[label]}: {count} distinct grids", flush=True)

#     # Extra labeled PNGs are optional. Originals use variant zero.
#     extra_rng = np.random.default_rng(seed + 2)
#     for name in sorted(available):
#         match = LABEL.fullmatch(name)
#         if not match or int(match[2]) == 0 or int(match[1]) >= len(NAMES):
#             continue
#         label = int(match[1])
#         with Image.open(os.path.join(directory, available[name])) as source:
#             original = source.convert("RGBA")
#         for index in range(321):
#             image = original if index == 0 else vary_labeled_drawing(original, extra_rng)
#             grid, _ = preprocess(image)
#             key = np.packbits(grid).tobytes()
#             if key not in seen:
#                 seen.add(key)
#                 features.append(extract_features(grid))
#                 labels.append(label)
#     return np.asarray(features), np.asarray(labels)


# def loss_and_gradients(inputs, labels, model):
#     """Mean softmax cross-entropy plus L2 weight decay, with manual backprop."""
#     hidden, scores = forward(inputs, model)
#     rows = np.arange(len(labels))
#     decay = .0002
#     loss = -np.log(np.maximum(scores[rows, labels], 1e-300)).mean()
#     loss += .5 * decay * (np.square(model["W1"]).sum() + np.square(model["W2"]).sum())
#     delta = scores.copy()
#     delta[rows, labels] -= 1
#     delta /= len(labels)
#     hidden_delta = (delta @ model["W2"].T) * (hidden > 0)
#     gradients = {"W2": hidden.T @ delta + decay * model["W2"], "b2": delta.sum(axis=0),
#                  "W1": inputs.T @ hidden_delta + decay * model["W1"], "b1": hidden_delta.sum(axis=0)}
#     return loss, gradients


# def fit(features, labels, seed=42):
#     rng = np.random.default_rng(seed)
#     mean = features.mean(axis=0)
#     scale = np.maximum(features.std(axis=0), 1e-6)
#     inputs = (features - mean) / scale
#     weights = {"W1": rng.normal(0, np.sqrt(2 / FEATURES), (FEATURES, HIDDEN)),
#                "b1": np.zeros(HIDDEN), "W2": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 10)),
#                "b2": np.zeros(10)}
#     first = {k: np.zeros_like(v) for k, v in weights.items()}
#     second = {k: np.zeros_like(v) for k, v in weights.items()}
#     step = 0
#     for epoch in range(100):
#         order = rng.permutation(len(labels))
#         rate = .002 if epoch < 75 else .0007
#         for start in range(0, len(order), 128):
#             batch = order[start:start + 128]
#             loss, gradients = loss_and_gradients(inputs[batch], labels[batch], weights)
#             step += 1
#             for key, grad in gradients.items():
#                 first[key] = .9 * first[key] + .1 * grad
#                 second[key] = .999 * second[key] + .001 * grad ** 2
#                 m = first[key] / (1 - .9 ** step)
#                 v = second[key] / (1 - .999 ** step)
#                 weights[key] -= rate * m / (np.sqrt(v) + 1e-8)
#         if (epoch + 1) % 25 == 0:
#             print(f"Epoch {epoch + 1}/100 | final mini-batch loss {loss:.4f}", flush=True)
#     return dict(weights, mean=mean, scale=scale)


# def train(directory=TRAIN_DIR, destination=PARAMETERS):
#     features, labels = training_set(directory)
#     model = fit(features, labels)
#     print(f"Saving trained parameters for {len(labels)} examples to {destination}")
#     np.savez(destination, **model, names=np.asarray(NAMES), version=np.asarray(VERSION))


# -------------------- End of training section --------------------

if __name__ == "__main__":
    # train()
    test()
