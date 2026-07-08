#include "gesture_core/recognizer.h"
#include "gesture_core/landmarks.h"
#include <math.h>
#include <string.h>

static float _dot(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static float _norm(const float *v, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    return sqrtf(s);
}

float gesture_cosine_similarity(const float *a, const float *b, int n) {
    float denom = _norm(a, n) * _norm(b, n);
    if (denom < 1e-9f) return 0.0f;
    return _dot(a, b, n) / denom;
}

static float _euclidean_distance(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return sqrtf(s);
}

float gesture_dtw_distance(const float *a, int n, const float *b, int m, int dim) {
    if (n == 0 || m == 0) return 1e30f;
    float buf0[GESTURE_MAX_TEMPLATE_FRAMES];
    float buf1[GESTURE_MAX_TEMPLATE_FRAMES];
    float *prev = buf0;
    float *curr = buf1;
    for (int j = 0; j < m; j++) prev[j] = 1e30f;
    for (int j = 0; j < m; j++) curr[j] = 1e30f;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            float cost = _euclidean_distance(&a[i * dim], &b[j * dim], dim);
            if (i == 0 && j == 0) curr[j] = cost;
            else if (i == 0) curr[j] = curr[j - 1] + cost;
            else if (j == 0) curr[j] = prev[j] + cost;
            else {
                float min = prev[j];
                if (curr[j - 1] < min) min = curr[j - 1];
                if (prev[j - 1] < min) min = prev[j - 1];
                curr[j] = cost + min;
            }
        }
        float *tmp = prev; prev = curr; curr = tmp;
        for (int j = 0; j < m; j++) curr[j] = 1e30f;
    }
    return prev[m - 1];
}

static void _extract_motion_vectors(const GestureFrame *frames, int frame_count,
                                      const int *keypoints, int keypoint_count,
                                      float *vectors, int dim) {
    for (int i = 1; i < frame_count; i++) {
        for (int k = 0; k < keypoint_count; k++) {
            int idx = keypoints[k];
            vectors[(i - 1) * dim + k * 2 + 0] = frames[i][idx].x - frames[i - 1][idx].x;
            vectors[(i - 1) * dim + k * 2 + 1] = frames[i][idx].y - frames[i - 1][idx].y;
        }
    }
}

static void _cap_sequence(float *seq, int *len, int max_len, int dim) {
    int n = *len;
    if (n <= max_len) return;
    float step = (float)n / (float)max_len;
    for (int i = 0; i < max_len; i++) {
        int src = (int)((float)i * step);
        for (int d = 0; d < dim; d++) {
            seq[i * dim + d] = seq[src * dim + d];
        }
    }
    *len = max_len;
}

void static_recognizer_init(StaticRecognizer *r, float threshold) {
    r->count = 0;
    r->threshold = threshold;
}

int static_recognizer_add_template(StaticRecognizer *r, const char *name, const GestureFrame frame) {
    if (r->count >= GESTURE_MAX_TEMPLATES) return -1;
    GestureFrame norm;
    if (gesture_normalize_frame(frame, norm) != 0) return -1;
    StaticTemplate *t = &r->templates[r->count++];
    strncpy(t->name, name, sizeof(t->name) - 1);
    t->name[sizeof(t->name) - 1] = '\0';
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        t->vector[i * 2 + 0] = norm[i].x;
        t->vector[i * 2 + 1] = norm[i].y;
    }
    return 0;
}

const char *static_recognizer_recognize(StaticRecognizer *r, const GestureFrame frame) {
    GestureFrame norm;
    if (gesture_normalize_frame(frame, norm) != 0) return NULL;
    float flat[GESTURE_STATIC_DIM];
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        flat[i * 2 + 0] = norm[i].x;
        flat[i * 2 + 1] = norm[i].y;
    }
    if (r->count == 0) return NULL;
    const char *best = NULL;
    float best_score = r->threshold;
    for (int i = 0; i < r->count; i++) {
        float score = gesture_cosine_similarity(flat, r->templates[i].vector, GESTURE_STATIC_DIM);
        if (score > best_score) {
            best_score = score;
            best = r->templates[i].name;
        }
    }
    return best;
}

void static_recognizer_clear(StaticRecognizer *r) { r->count = 0; }

void dynamic_recognizer_init(DynamicRecognizer *r, float threshold, int max_frames) {
    r->count = 0;
    r->threshold = threshold;
    if (max_frames < 1) max_frames = 1;
    if (max_frames > GESTURE_MAX_TEMPLATE_FRAMES) max_frames = GESTURE_MAX_TEMPLATE_FRAMES;
    r->max_frames = max_frames;
    r->keypoints[0] = 0; r->keypoints[1] = 4; r->keypoints[2] = 8;
    r->keypoints[3] = 12; r->keypoints[4] = 16;
}

int dynamic_recognizer_add_template(DynamicRecognizer *r, const char *name,
                                    const GestureFrame *frames, int frame_count) {
    if (r->count >= GESTURE_MAX_TEMPLATES || frame_count < 2) return -1;
    if (frame_count - 1 > GESTURE_MAX_TEMPLATE_FRAMES) return -1;
    DynamicTemplate *t = &r->templates[r->count++];
    strncpy(t->name, name, sizeof(t->name) - 1);
    t->name[sizeof(t->name) - 1] = '\0';
    float vectors[GESTURE_MAX_TEMPLATE_FRAMES][GESTURE_DYNAMIC_DIM];
    _extract_motion_vectors(frames, frame_count, r->keypoints, GESTURE_DYNAMIC_KEYPOINTS,
                            (float *)vectors, GESTURE_DYNAMIC_DIM);
    int len = frame_count - 1;
    _cap_sequence((float *)vectors, &len, r->max_frames, GESTURE_DYNAMIC_DIM);
    t->frame_count = len;
    for (int i = 0; i < len; i++) {
        for (int d = 0; d < GESTURE_DYNAMIC_DIM; d++) {
            t->vectors[i][d] = vectors[i][d];
        }
    }
    return 0;
}

const char *dynamic_recognizer_recognize(DynamicRecognizer *r, const GestureFrame *frames, int frame_count) {
    if (frame_count < 2) return NULL;
    if (r->count == 0) return NULL;
    if (frame_count - 1 > GESTURE_MAX_TEMPLATE_FRAMES) return NULL;
    float vectors[GESTURE_MAX_TEMPLATE_FRAMES][GESTURE_DYNAMIC_DIM];
    _extract_motion_vectors(frames, frame_count, r->keypoints, GESTURE_DYNAMIC_KEYPOINTS,
                            (float *)vectors, GESTURE_DYNAMIC_DIM);
    int len = frame_count - 1;
    _cap_sequence((float *)vectors, &len, r->max_frames, GESTURE_DYNAMIC_DIM);

    const char *best = NULL;
    float best_dist = 1e30f;
    for (int i = 0; i < r->count; i++) {
        DynamicTemplate *t = &r->templates[i];
        float dist = gesture_dtw_distance((float *)vectors, len, (float *)t->vectors, t->frame_count, GESTURE_DYNAMIC_DIM);
        float norm = dist / (float)(len > t->frame_count ? len : t->frame_count);
        if (norm < best_dist) {
            best_dist = norm;
            best = t->name;
        }
    }
    if (best_dist <= r->threshold) return best;
    return NULL;
}

void dynamic_recognizer_clear(DynamicRecognizer *r) { r->count = 0; }
