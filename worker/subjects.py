"""GPL-3.0: ephemeral, local person-instance selection for RVM.

No identity recognition or image persistence. Ambiguous matches fail closed.
Coordinates for selection use the centered 16:9 live view; instance masks keep
their source-image coordinates so native photo masking is never a bbox crop.
"""
import io
import sys
import threading
import time
import uuid

import numpy as np
from PIL import Image, ImageFilter


class SubjectBlocked(ValueError):
    pass


def overlap(a, b):
    lo = np.maximum(a[:2], b[:2]); hi = np.minimum(a[2:], b[2:])
    intersection = np.prod(np.maximum(0, hi - lo))
    return float(intersection / max(1e-8, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection))


def dilate(values, size=3):
    return np.asarray(Image.fromarray(values.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(size))) > 0


def grow_support(support, blocked, alpha):
    """Extend the kept people's coarse support over the matte that is attached to them.

    The instance mask is about 20 photo pixels per cell and can miss a shoe, a
    hand or a hem that the matte cut out correctly. The kept people and the
    removed ones grow over the matte together, one cell per step, so a limb goes
    to whoever it is closest to and nobody grows into a removed person's mask.
    Growth stays within a fraction of the group's height; detached residue is
    never reached.
    """
    base = np.asarray(support); kept = base > 127
    rows = np.flatnonzero(kept.any(axis=1))
    if not len(rows): return support
    h, w = kept.shape
    small = np.asarray(Image.fromarray(alpha).resize((w, h), Image.Resampling.BOX)) > 40
    other = blocked & ~kept; free = small & ~kept & ~other
    start = kept
    for _ in range(max(4, round((rows[-1] - rows[0] + 1) * .08))):
        mine = dilate(kept) & free
        theirs = dilate(other) & free & ~mine
        if not mine.any(): break
        kept = kept | mine; other = other | theirs; free = free & ~mine & ~theirs
    if np.array_equal(kept, start): return support
    soft = np.asarray(Image.fromarray(dilate(kept & ~start, 5).astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(.6)))
    values = np.maximum(base, soft); values[other] = np.minimum(values, base)[other]
    return Image.fromarray(values)


class PersonDetector:
    def __init__(self, model, threads=2):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(2, threads)); options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def detect(self, image, native=False):
        edge = 640 if native else 320
        w, h = image.size; ratio = min(edge / w, edge / h)
        nw, nh = round(w * ratio), round(h * ratio); px, py = (edge - nw) // 2, (edge - nh) // 2
        padded = Image.new("RGB", (edge, edge), (114, 114, 114))
        padded.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (px, py))
        tensor = np.asarray(padded, dtype=np.float32).transpose(2, 0, 1)[None] / 255
        prediction, proto = self.session.run(None, {self.input: tensor})
        prediction = prediction[0]; proto = proto[0]
        scores = prediction[:, 4] * prediction[:, 5]
        rows = prediction[(scores >= .3) & (prediction[:, 5:85].argmax(axis=1) == 0)]
        if not len(rows): return []
        scores = rows[:, 4] * rows[:, 5]
        boxes = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2), axis=1)
        order = scores.argsort()[::-1][:100]; keep = []
        while len(order) and len(keep) < 24:
            chosen = int(order[0]); keep.append(chosen)
            order = np.asarray([j for j in order[1:] if overlap(boxes[chosen], boxes[j]) < .45], dtype=np.int64)
        # Evaluate only person coefficients. Keep low-resolution instance support
        # separate from RVM alpha, which retains native hair/edge precision.
        logits = rows[keep, 85:] @ proto.reshape(32, -1)
        masks = (1 / (1 + np.exp(-np.clip(logits, -30, 30)))).reshape(-1, proto.shape[1], proto.shape[2])
        sw, sh = 256, max(1, round(h * 256 / w))
        small_rgb = np.asarray(image.resize((sw, sh), Image.Resampling.BILINEAR))
        view_w, view_h = min(w, h * 16 / 9), min(h, w * 9 / 16)
        ox, oy = (w - view_w) / 2, (h - view_h) / 2
        people = []
        for index, chosen in enumerate(keep):
            box = boxes[chosen]
            ys, xs = np.ogrid[:proto.shape[1], :proto.shape[2]]
            clipped = masks[index] * ((xs >= box[0] / edge * proto.shape[2]) & (xs < box[2] / edge * proto.shape[2]) & (ys >= box[1] / edge * proto.shape[1]) & (ys < box[3] / edge * proto.shape[1]))
            mask_image = Image.fromarray(np.uint8(clipped * 255)).resize((edge, edge), Image.Resampling.BILINEAR)
            support = np.asarray(mask_image.crop((px, py, px + nw, py + nh)).resize((sw, sh), Image.Resampling.BILINEAR)) > 100
            if support.sum() < 12: continue
            source_box = (box - [px, py, px, py]) / ratio
            view_box = (source_box - [ox, oy, ox, oy]) / [view_w, view_h, view_w, view_h]
            pixels = small_rgb[support].astype(np.int32) // 32
            histogram = np.bincount(pixels[:, 0] * 64 + pixels[:, 1] * 8 + pixels[:, 2], minlength=512).astype(np.float32)
            histogram /= max(1, histogram.sum())
            people.append({"box": view_box, "mask": support, "hist": histogram, "area": float(support.mean()), "score": float(scores[chosen])})
        return people


def _session(model, threads, disabled_optimizers=None):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, min(2, threads)); options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"], disabled_optimizers=disabled_optimizers)


class SceneScorer:
    """Relative depth (Depth Anything V2 Small) and frontal faces (YuNet), both ONNX on CPU.

    The depth map is relative: larger values are closer. Nothing is stored beyond the latest frame."""

    def __init__(self, depth_model, face_model, threads=2):
        # onnxruntime 1.24 (bundled runtime) fails to load the fp16 export when it
        # fuses its layer norms; the unfused graph gives the same depth.
        self.depth = _session(depth_model, threads, ["SimplifiedLayerNormFusion"]); self.depth_input = self.depth.get_inputs()[0]
        self.face = _session(face_model, threads); self.face_outputs = [v.name for v in self.face.get_outputs()]

    def depth_map(self, image, edge):
        w, h = image.size; ratio = edge / max(w, h)
        nw, nh = max(14, round(w * ratio / 14) * 14), max(14, round(h * ratio / 14) * 14)
        x = np.asarray(image.resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.float32) / 255
        x = ((x - (.485, .456, .406)) / (.229, .224, .225)).transpose(2, 0, 1)[None]
        x = x.astype(np.float16 if "float16" in self.depth_input.type else np.float32)
        depth = np.asarray(self.depth.run(None, {self.depth_input.name: x})[0], dtype=np.float32).squeeze()
        return depth

    def faces(self, image):
        w, h = image.size; scale = min(640 / w, 640 / h)
        sample = Image.new("RGB", (640, 640))
        sample.paste(image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR), (0, 0))
        tensor = np.asarray(sample, dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1)[None].copy()
        values = dict(zip(self.face_outputs, self.face.run(None, {"input": tensor})))
        found = []
        for stride in (8, 16, 32):
            scores = np.sqrt(np.clip(values[f"cls_{stride}"][0, :, 0], 0, 1) * np.clip(values[f"obj_{stride}"][0, :, 0], 0, 1))
            for index in np.flatnonzero(scores >= .6):
                cy, cx = divmod(int(index), 640 // stride)
                dx, dy, dw, dh = values[f"bbox_{stride}"][0, index]
                fw, fh = np.exp(dw) * stride / scale, np.exp(dh) * stride / scale
                fx, fy = (cx + dx) * stride / scale, (cy + dy) * stride / scale
                points = values[f"kps_{stride}"][0, index].reshape(5, 2)
                points = (points + (cx, cy)) * stride / scale
                right_eye, left_eye, nose = points[0], points[1], points[2]
                yaw = abs(nose[0] - (right_eye[0] + left_eye[0]) / 2) / max(1., float(np.linalg.norm(left_eye - right_eye)))
                found.append((float(scores[index]), np.array([fx - fw / 2, fy - fh / 2, fx + fw / 2, fy + fh / 2]), float(np.clip(1 - yaw / .45, 0, 1))))
        selected = []
        for item in sorted(found, key=lambda item: -item[0]):
            if all(overlap(item[1], other[1]) < .3 for other in selected): selected.append(item)
        return [{"box": box, "facing": score * frontal} for score, box, frontal in selected]

    def observe(self, image, edge):
        return {"depth": self.depth_map(image, edge), "faces": self.faces(image), "size": image.size}


# Without a visible face a person gets this share of the facing points. A profile that
# happens to be detected must not count for less than a face that is not seen at all.
FACE_UNSEEN = .3
# A guest kept in the last live frame stays down to this many points below the threshold.
KEPT_MARGIN = 8
# People stand on one floor, so whoever's feet are higher in the picture is farther away.
HORIZON = .5
FEET_CUT = .985


def nearness(person):
    return max(0., min(float(person["box"][3]), 1.) - HORIZON)


def body_width(person):
    """Median visible width; unlike the box it ignores a raised arm."""
    rows = person["mask"].sum(axis=1)
    return float(np.median(rows[rows > 0])) if rows.any() else 0.


def is_behind(outsider, target, slack=1.):
    """True only when the outsider is certainly farther away, so it cannot cover the target."""
    if min(outsider["box"][3], target["box"][3]) >= FEET_CUT:
        return body_width(outsider) < body_width(target) * .7 * slack
    return nearness(outsider) < nearness(target) * .85 * slack


def on_person(mask, box, image_size):
    """Whether the face centre lies on this silhouette, allowing for the slight lag of the face model."""
    row = int((box[1] + box[3]) / 2 / image_size[1] * mask.shape[0]); column = int((box[0] + box[2]) / 2 / image_size[0] * mask.shape[1])
    return bool(mask[max(0, row - 2):row + 3, max(0, column - 2):column + 3].any())


def score_people(people, scene, image_size):
    """Score 0-100 per person: 50% closeness to the nearest person, 30% facing the camera, 20% height."""
    w, h = image_size
    view_w, view_h = min(w, h * 16 / 9), min(h, w * 9 / 16); ox, oy = (w - view_w) / 2, (h - view_h) / 2
    faces = [((f["box"] - [ox, oy, ox, oy]) / [view_w, view_h, view_w, view_h], f["facing"], f["box"]) for f in scene["faces"]]
    depth = scene["depth"]
    for person in people:
        grid = person["mask"]
        resized = np.asarray(Image.fromarray(depth).resize((grid.shape[1], grid.shape[0]), Image.Resampling.BILINEAR))
        core = np.asarray(Image.fromarray(grid.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(3))) > 0
        person["depth"] = float(np.median(resized[core if core.sum() >= 12 else grid]))
        x1, y1, x2, y2 = person["box"]; top = y1 + .45 * (y2 - y1)
        mine = [(facing, box[3] - box[1]) for box, facing, source in faces if on_person(grid, source, image_size) and x1 <= (box[0] + box[2]) / 2 <= x2 and y1 - .02 <= (box[1] + box[3]) / 2 <= top]
        person["facing"], person["head"] = max(mine, default=(None, None))
    if not people: return people
    nearest = max(max(p["depth"] for p in people), 1e-6); tallest = max(max(p["box"][3] - p["box"][1] for p in people), 1e-6)
    biggest_head = max((p["head"] for p in people if p["head"]), default=None)
    for person in people:
        # Depth is only relative (unknown offset), so it is blended with head
        # size, which shrinks in proportion to real distance.
        close = float(np.clip((person["depth"] / nearest - .45) / .35, 0, 1))
        if person["head"]: close = (close + float(np.clip((person["head"] / biggest_head - .55) / .30, 0, 1))) / 2
        facing = max(FACE_UNSEEN, person["facing"] or 0.)
        # Height tells distant people apart. A child, or a friend whose legs are hidden
        # by the front row, is short but just as close and keeps the points.
        size = max(close, float(np.clip(((person["box"][3] - person["box"][1]) / tallest - .45) / .40, 0, 1)))
        person["subjectScore"] = round(100 * (.5 * close + .3 * facing + .2 * size))
    return people


class SubjectSelector:
    def __init__(self, detector, clock=time.monotonic, scorer=None, background=True):
        self.detector = detector; self.clock = clock; self.scorer = scorer; self.background = background
        self.scene = None; self.scene_at = -1e9; self.scene_job = None; self.scene_lock = threading.Lock()
        self.reset()

    def reset(self):
        self.policy = None; self.tracks = {}; self.guests = []; self.next_id = 1; self.selected = []
        self.lock_id = None; self.stable_since = None; self.last_at = 0; self.last_source = None
        self.lost = False; self.lock_density = {}; self.blocked = None
        self.state = {"ready": False, "reason": "select", "count": 0, "locked": False}

    def configure(self, policy):
        self.reset(); self.policy = policy
        with self.scene_lock: self.scene = None; self.scene_at = -1e9

    def lock(self):
        if not self.state["ready"] or self.clock() - self.last_at > .5:
            raise SubjectBlocked("SUBJECT_NOT_READY")
        self.lock_id = self.lock_id or str(uuid.uuid4())
        self.lock_density = {key: self.tracks[key]["area"] / max(1e-6, np.prod(self.tracks[key]["box"][2:] - self.tracks[key]["box"][:2])) for key in self.selected}
        self.state = {**self.state, "locked": True, "lockId": self.lock_id}
        return self.state

    def unlock(self):
        policy = self.policy; self.configure(policy)
        return self.state

    def eligible(self, person):
        x1, _, x2, y2 = person["box"]; zone = self.policy["zone"]
        return zone["x"] <= (x1 + x2) / 2 <= zone["x"] + zone["width"] and zone["y"] <= y2 <= zone["y"] + zone["height"]

    @staticmethod
    def cost(previous, current):
        a, b = previous["box"], current["box"]
        center = np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / 2)
        similarity = np.minimum(previous["hist"], current["hist"]).sum()
        if center > .22 or similarity < .32: return 10.
        return float(.5 * (1 - overlap(a, b)) + .5 * (1 - similarity))

    def match(self, people, native):
        matches = {}; used = set(); ambiguous = False
        # Match the locked cohort first; never let an outsider steal its slot.
        ids = self.selected if native else sorted(self.tracks, key=lambda key: key not in self.selected)
        for identity in ids:
            previous = self.tracks.get(identity)
            if previous is None: continue
            ranked = sorted((self.cost(previous, person), i) for i, person in enumerate(people) if i not in used)
            if not ranked or ranked[0][0] >= .67: continue
            if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .08:
                if identity in self.selected: ambiguous = True
                continue
            _, index = ranked[0]; used.add(index); matches[identity] = people[index]
        if not native:
            for i, person in enumerate(people):
                if i not in used:
                    matches[self.next_id] = person; self.next_id += 1
        return matches, ambiguous

    def live_scene(self, image):
        # Depth and faces lag the live frame by up to ~0.3 s; they are looked up
        # by position, so people from the current frame need no track matching.
        with self.scene_lock:
            busy = self.scene_job is not None and self.scene_job.is_alive()
            stale = self.clock() - self.scene_at
        if not busy and stale >= .3:
            sample = image.copy(); policy = self.policy
            def observe():
                try: scene = self.scorer.observe(sample, 308)
                except Exception as error:
                    print(f"subject scene failed: {error}", file=sys.stderr, flush=True); scene = None
                with self.scene_lock:
                    if self.policy is policy: self.scene = scene; self.scene_at = self.clock()
            if self.background:
                self.scene_job = threading.Thread(target=observe, daemon=True); self.scene_job.start()
            else: observe()
        with self.scene_lock:
            if self.scene is None or self.scene["size"] != image.size or self.clock() - self.scene_at > 2: return None
            return self.scene

    @staticmethod
    def score_support(kept, dropped, scene):
        union = np.logical_or.reduce([p["mask"] for p in kept])
        depth = np.asarray(Image.fromarray(scene["depth"]).resize((union.shape[1], union.shape[0]), Image.Resampling.BILINEAR))
        # Per-pixel depth keeps hair, hands and held props the coarse instance
        # mask misses, but only close to a kept person and in front of the depth
        # of anyone removed.
        farthest_kept = min(p["depth"] for p in kept); cutoff = farthest_kept * .8
        behind = [p["depth"] for p in dropped if p["depth"] < farthest_kept]
        if behind: cutoff = max(cutoff, (max(behind) + farthest_kept) / 2)
        band = np.asarray(Image.fromarray(union.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(9))) > 0
        base = union | (band & (depth >= cutoff))
        support = Image.fromarray(base.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(.6))
        if dropped:
            # The coarse instance mask misses a removed person's outline; widen it
            # but never into a kept person's own mask.
            excluded = np.logical_or.reduce([p["mask"] for p in dropped])
            excluded = (np.asarray(Image.fromarray(excluded.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0) & ~union
            values = np.array(support); values[excluded] = 0; support = Image.fromarray(values)
        return support

    @staticmethod
    def removed(kept, others):
        """Cells of everyone cut out of the photo; a kept person's own mask always wins."""
        union = np.logical_or.reduce([p["mask"] for p in kept])
        return np.logical_or.reduce([p["mask"] for p in others]) & ~union if others else np.zeros_like(union)

    def was_guest(self, person):
        return any(self.cost(guest, person) < .67 for guest in self.guests)

    def evaluate_score(self, image, native, source):
        now = self.clock()
        if native and (not self.lock_id or now - self.last_at > 15):
            raise SubjectBlocked("SUBJECT_LOCK_EXPIRED")
        people = self.detector.detect(image, native)
        scene = self.scorer.observe(image, 364) if native else self.live_scene(image)
        threshold = self.policy.get("threshold", 75); kept = []; dropped = []
        if scene is not None and people:
            score_people(people, scene, image.size)
            # The best-scoring person is always a guest, so a strict threshold
            # can narrow the group but never empty the photo.
            best = max(people, key=lambda p: p["subjectScore"])
            # Scores move a little between frames and between the live view and the photo.
            # Without a margin a guest near the threshold would vanish from the photo.
            kept = [p for p in people if p is best or p["subjectScore"] >= threshold or (p["subjectScore"] >= threshold - KEPT_MARGIN and self.was_guest(p))]
            dropped = [p for p in people if all(p is not k for k in kept)]
        scores = sorted((p["subjectScore"] for p in people if "subjectScore" in p), reverse=True)[:24]
        if not native:
            reason = None
            if not kept: reason = "select"
            elif len(kept) > self.policy["maxPeople"]: reason = "too_many"
            if reason or (self.last_at and now - self.last_at > .5): self.stable_since = None
            if reason is None and self.stable_since is None: self.stable_since = now
            ready = reason is None and (now - self.stable_since) * 1000 >= self.policy["stableMs"]
            if kept: self.guests = kept
            self.last_at = now; self.last_source = source
            self.state = {"ready": ready, "reason": reason or ("ready" if ready else "stabilizing"), "count": len(kept), "locked": bool(self.lock_id), "lockId": self.lock_id, "mode": "score"}
        # A native still is never blocked by scoring: with nobody found the
        # RVM matte is kept whole rather than cancelling the capture.
        support = self.score_support(kept, dropped, scene) if kept else None
        self.blocked = self.removed(kept, dropped) if kept else None
        metadata = {**self.state, "verifiedNative": native, "count": len(kept), "threshold": threshold, "scores": scores, "selectionApplied": support is not None}
        return support, metadata

    def evaluate(self, image, native=False, source=None):
        if self.policy["mode"] == "score":
            if self.scorer is None: raise SubjectBlocked("SUBJECT_MODEL_UNAVAILABLE")
            return self.evaluate_score(image, native, source)
        if self.policy["mode"] == "all":
            now = self.clock()
            # Retain the frame/capture lease without selecting or filtering people.
            if native and (not self.lock_id or now - self.last_at > 15):
                raise SubjectBlocked("SUBJECT_LOCK_EXPIRED")
            if not native:
                self.last_at = now; self.last_source = source
                self.state = {"ready": True, "reason": "ready", "count": 0, "locked": bool(self.lock_id), "lockId": self.lock_id, "mode": "all", "selectionApplied": False}
            return None, {**self.state, "verifiedNative": native}
        people = self.detector.detect(image, native)
        now = self.clock(); matches, ambiguous = self.match(people, native)
        if native and (not self.lock_id or self.lost or now - self.last_at > 15):
            raise SubjectBlocked("SUBJECT_LOCK_EXPIRED")
        if not self.lock_id and not native:
            selected = [identity for identity, person in matches.items() if self.eligible(person)]
            if selected != self.selected: self.stable_since = None
            self.selected = selected
        targets = [matches[key] for key in self.selected if key in matches]
        outsiders = [person for person in people if all(person is not target for target in targets)]
        reason = None
        if not targets: reason = "select"
        elif len(targets) != len(self.selected): reason = "lost"
        elif len(targets) > self.policy["maxPeople"]: reason = "too_many"
        elif ambiguous: reason = "ambiguous"
        elif self.policy["mode"] == "area" and any(not self.eligible(p) for p in targets): reason = "outside_area"
        elif any(p["box"][0] < .005 or p["box"][1] < .005 or p["box"][2] > .995 or p["box"][3] > .995 for p in targets): reason = "clipped"
        for identity in self.selected:
            current = matches.get(identity); previous = self.tracks.get(identity)
            if self.lock_id and current and previous and current["area"] < previous["area"] * .65: reason = "occluded"
            if self.lock_id and current:
                density = current["area"] / max(1e-6, np.prod(current["box"][2:] - current["box"][:2]))
                if density < self.lock_density.get(identity, density) * .65: reason = "occluded"
        # The full photo measures slightly differently from the live view that was just accepted.
        slack = 1.08 if native else 1.
        for target in targets:
            grown = np.asarray(Image.fromarray(target["mask"].astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0
            # Someone passing behind is cut out below; only a person who may cover the target blocks.
            if any(np.any(grown & outsider["mask"]) and not is_behind(outsider, target, slack) for outsider in outsiders): reason = "occluded"
        if not native:
            # Missing/unsafe observations cannot advance the baseline or reassign
            # locked IDs. After a long gap require explicit group reselection.
            if self.lock_id and (reason in {"select", "lost", "ambiguous"} or (self.last_at and now - self.last_at > 2)): self.lost = True
            if self.lost: reason = "lost"
            if reason or (self.last_at and now - self.last_at > .5): self.stable_since = None
            if reason is None and self.stable_since is None: self.stable_since = now
            ready = reason is None and (now - self.stable_since) * 1000 >= self.policy["stableMs"]
            if not self.lock_id:
                self.tracks = matches
            elif reason is None:
                self.tracks = {key: matches[key] for key in self.selected}
            self.last_at = now; self.last_source = source
            self.state = {"ready": ready, "reason": reason or ("ready" if ready else "stabilizing"), "count": len(targets), "locked": bool(self.lock_id), "lockId": self.lock_id, "mode": self.policy["mode"]}
        else:
            if reason: raise SubjectBlocked("SUBJECT_" + reason.upper())
        self.blocked = None
        if not targets or self.lost or ambiguous:
            support = Image.new("L", (256, max(1, round(image.height * 256 / image.width))))
        else:
            union = np.logical_or.reduce([p["mask"] for p in targets])
            support = Image.fromarray(union.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(.6))
            self.blocked = self.removed(targets, outsiders)
            if outsiders:
                # Where both masks overlap the pixel belongs to the target, who stands in front.
                excluded = np.logical_or.reduce([p["mask"] for p in outsiders]) & ~union
                values = np.array(support); values[excluded] = 0; support = Image.fromarray(values)
        metadata = {**self.state, "verifiedNative": native, "count": len(targets)}
        return support, metadata

    @staticmethod
    def filter_alpha(mask, width, height, support, blocked=None):
        alpha = np.frombuffer(mask, dtype=np.uint8).reshape(height, width)
        if blocked is not None: support = grow_support(support, blocked, alpha)
        gate = np.asarray(support.resize((width, height), Image.Resampling.BILINEAR))
        # uint16 keeps multiplication exact without a full float native tensor.
        result = np.empty_like(alpha)
        for y in range(0, height, 128):
            result[y:y+128] = ((alpha[y:y+128].astype(np.uint16) * gate[y:y+128] + 127) // 255).astype(np.uint8)
        return result.tobytes()
