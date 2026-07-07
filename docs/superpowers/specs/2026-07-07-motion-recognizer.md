# Motion Recognizer Design

## Motivation

The original `DynamicRecognizer` compared 21-landmark pose sequences using DTW on normalized positions. The problems:

1. **Wrong feature space** — 21 landmarks × (x,y) per frame are pose descriptors, not motion descriptors. A hand at different positions but making the same "swipe" motion produces very different DTW distances.
2. **Magnitude distortion** — Each per-frame distance is accumulated; the threshold is coupled to recording length. A 9-frame swipe and a 90-frame swipe have drastically different raw distances.
3. **Interpolation artifacts** — Short recordings (e.g., 0.3 s → 9 frames) get upsampled to 32 frames via linear interpolation, creating artificial frames that don't match real motion.
4. **No direction semantics** — The system doesn't know whether a hand is moving left, right, up, or down. All it sees is numerical distance.

## Approach: Motion-Vector DTW

Replace pose-sequence matching with motion-pattern matching:

| Aspect | Old | New |
|--------|-----|-----|
| Keypoints | 21 landmarks | 5 keypoints (wrist + 4 fingertips) |
| Feature per frame | (x, y, z) positions | (dx, dy) frame-to-frame deltas |
| Dimensionality | 63-D → 2016 floats | 10-D → ≤600 floats |
| Translation invariance | Requires `normalize_frame` | Inherent (dx,dy) |
| Resampling | Linear interpolation to 32 | Downsample only, cap at 60 |
| DTW distance | Raw cumulative sum | Path-length normalized |
| Threshold meaning | Arbitrary | Average per-step motion error |
| Semantic encoding | None | Direction encoded in sign of dx/dy |

## Feature Extraction

### Keypoints

```
landmark[0]  — wrist      → captures hand-body displacement
landmark[4]  — thumb tip  → captures grip/pinch
landmark[8]  — index tip  → captures pointing/waving
landmark[12] — middle tip → secondary finger for differentiation
landmark[16] — ring tip   → open/closed hand
```

### Motion Vector Computation

For each consecutive frame pair `(frame[i-1], frame[i])` and each keypoint `k`:

```
dx[k] = frame[i][k].x - frame[i-1][k].x
dy[k] = frame[i][k].y - frame[i-1][k].y
```

A sequence of N frames produces (N-1) motion vectors, each 10-D.

### Advantages over Position-Based Features

1. **Translation invariant** — A hand moving right at the top of the frame and at the bottom produces identical dx values.
2. **Scale invariant** — Motion magnitude is relative to the landmark coordinate space (already normalized to `[0,1]` by the pipeline). Small hands and large hands at the same distance produce similar dx/dy.
3. **Encodes direction** — dx > 0 means rightward motion, dy < 0 means upward motion. This is the semantic signal the old system lacked.
4. **No dummy frames** — Short recordings stay at their natural length; no interpolation creates fake data.

## Resampling: Cap Only

```python
def _cap_sequence(sequence: list, max_frames: int) -> list:
    """Reduce to max_frames by dropping evenly; never interpolate."""
    n = len(sequence)
    if n <= max_frames:
        return sequence
    step = n / max_frames
    return [sequence[int(i * step)] for i in range(max_frames)]
```

| Recording | Frames | After cap(60) |
|-----------|--------|---------------|
| 0.3 s snap | 9 | 9 (unchanged) |
| 1.0 s gesture | 30 | 30 (unchanged) |
| 3.0 s slow | 90 | 60 (dropped 30) |

Default `max_frames = 60`. A typical 1-second recording at 30 fps (~30 frames) never hits the cap.

## DTW with Path-Length Normalization

The raw DTW distance `dist` is the cumulative per-step cost, which scales with sequence length. Normalize it:

```python
norm_dist = dist / max(len(live), len(template))
```

Threshold `0.04` now means "average per-frame motion error of 0.04 in normalized landmark space". This is independent of recording duration.

## Threshold Guidance

With 5 keypoints (10-D per motion vector), typical normalized distances:

| Scenario | norm_dist |
|----------|-----------|
| Self-match (identical recording) | 0.000 |
| Same gesture, natural variation | 0.010–0.040 |
| Different gesture | > 0.080 |
| Random hand movement | > 0.150 |

Default threshold: `0.04` (tunable via `--dynamic-threshold`).

## Implementation Plan

### Files to modify

| File | Change |
|------|--------|
| `gesture_core/recognizer.py` | Replace `DynamicRecognizer` internals |
| `tests/test_recognizer.py` | Replace dynamic tests with motion-vector tests |
| `main.py` | Update default threshold (already parameterized) |

### Class API (unchanged)

```python
class DynamicRecognizer:
    def __init__(self, threshold: float = 0.04,
                 max_frames: int = 60,
                 target_len: int = 32): ...
    def add_template(self, name: str,
                     sequence: Sequence[LandmarkFrame]) -> None: ...
    def recognize(self, sequence: Sequence[LandmarkFrame])
         -> Optional[str]: ...
    def clear(self) -> None: ...
```

The `target_len` parameter is retained for backward compatibility but only used as the DTW resample target (the motion vectors are already capped at `max_frames` which is higher).

Actually: `target_len` is no longer needed since we cap (never interpolate). Remove it or deprecate it to `max_frames`.

### Internal Pipeline

```
add_template(sequence):
  1. _extract_motion_vectors(sequence) → List[10D vector]
  2. _cap_sequence(motion, max_frames)  → capped list
  3. templates.append((name, capped))

recognize(sequence):
  1. _extract_motion_vectors(sequence) → live motion
  2. _cap_sequence(live, max_frames)   → capped
  3. For each (name, template):
       dist = _dtw_distance(live, template)
       norm_dist = dist / max(len(live), len(template))
       if norm_dist < best: ...
  4. if best_norm_dist <= threshold: return name
```

## Backward Compatibility

- Old templates (from the 21-landmark or wrist-only `DynamicRecognizer`) are incompatible. Users must re-record gestures.
- The `StaticRecognizer` is unaffected.
- The JSON template format (`storage.py`) is unchanged — templates store raw `LandmarkFrame` sequences, and the recognizer transforms them into features at registration time.

## Testing

| Test | What it verifies |
|------|-----------------|
| `test_dynamic_recognizer_self_match` | Self-match norm_dist ≈ 0 |
| `test_dynamic_recognizer_no_match` | Different gesture → norm_dist > threshold |
| `test_dynamic_recognizer_scale_invariant` | Same motion at different positions → match |
| `test_dynamic_recognizer_speed_invariant` | Same motion faster/slower → DTW aligns, match |
| `test_motion_vectors_shape` | 5 keypoints → 10 features per frame |
| `test_cap_sequence_noop` | 30 frames, cap 60 → 30 |
| `test_cap_sequence_drops` | 100 frames, cap 60 → 60 |
| `test_cap_sequence_no_interpolation` | 5 frames, cap 60 → 5 (not upsampled) |
