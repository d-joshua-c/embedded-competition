#include "gesture_core/landmarks.h"
#include <math.h>

int gesture_frame_to_list(const GestureFrame frame, float out[GESTURE_VALUES_COUNT]) {
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        out[i * 3 + 0] = frame[i].x;
        out[i * 3 + 1] = frame[i].y;
        out[i * 3 + 2] = frame[i].z;
    }
    return 0;
}

int gesture_frame_from_list(const float values[GESTURE_VALUES_COUNT], GestureFrame out) {
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        out[i].x = values[i * 3 + 0];
        out[i].y = values[i * 3 + 1];
        out[i].z = values[i * 3 + 2];
    }
    return 0;
}

float gesture_distance_between(const GesturePoint *a, const GesturePoint *b) {
    float dx = a->x - b->x;
    float dy = a->y - b->y;
    float dz = a->z - b->z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

/* Uses wrist-to-middle-MCP distance as a reference length for scale-invariant
   normalization. This distance is relatively stable across hand sizes and
   poses, providing a consistent scaling factor. */
float gesture_scale(const GestureFrame frame) {
    return gesture_distance_between(&frame[GESTURE_WRIST_INDEX], &frame[GESTURE_MIDDLE_MCP_INDEX]);
}

int gesture_normalize_frame(const GestureFrame frame, GestureFrame out) {
    float s = gesture_scale(frame);
    if (s == 0.0f) return -1;
    float inv = 1.0f / s;
    /* Translate so wrist is at origin */
    float wx = frame[GESTURE_WRIST_INDEX].x;
    float wy = frame[GESTURE_WRIST_INDEX].y;
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        out[i].x = (frame[i].x - wx) * inv;
        out[i].y = (frame[i].y - wy) * inv;
        out[i].z = 0.0f;  /* z is discarded — output is a 2D normalized representation */
    }
    return 0;
}
