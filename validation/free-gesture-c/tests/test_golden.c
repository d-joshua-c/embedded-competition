#include "test.h"
#include "golden.h"
#include "gesture_core/landmarks.h"
#include "gesture_core/recognizer.h"
#include <assert.h>
#include <math.h>

/* ------------------------------------------------------------------ */
/*  Synthetic frame builders — identical layout as Python generator   */
/* ------------------------------------------------------------------ */

static GesturePoint _make_point(float x, float y, float z) {
    GesturePoint p = {x, y, z};
    return p;
}

static void _build_frame(GestureFrame frame, float offset_x, float offset_y) {
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        frame[i] = _make_point(
            0.1f + offset_x + i * 0.01f,
            0.2f + offset_y + i * 0.005f,
            0.0f
        );
    }
}

static void _build_sequence(GestureFrame *seq, int length, float dx, float dy) {
    for (int i = 0; i < length; i++) {
        _build_frame(seq[i], i * dx, i * dy);
    }
}

/* ------------------------------------------------------------------ */
/*  Static golden: template vs. different query frame                  */
/* ------------------------------------------------------------------ */

static void test_static_golden(void) {
    GestureFrame template_frame = {0};
    GestureFrame query_frame = {0};
    _build_frame(template_frame, 0.0f, 0.0f);
    /* Query frame with different landmark layout (bent fingers) */
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        float x = 0.1f + i * 0.01f;
        float y = 0.2f + i * 0.005f;
        if (i >= 5 && i <= 8) {     /* index finger — bend up-left */
            x += 0.012f;
            y += 0.010f;
        }
        if (i >= 13 && i <= 16) {   /* ring finger — bend down-right */
            x += 0.006f;
            y -= 0.008f;
        }
        if (i >= 17 && i <= 20) {   /* pinky — spread more */
            x += 0.008f;
            y -= 0.005f;
        }
        query_frame[i] = _make_point(x, y, 0.0f);
    }

    StaticRecognizer sr;
    static_recognizer_init(&sr, 0.0f);
    static_recognizer_add_template(&sr, "golden_static_template", template_frame);

    /* Normalize both frames and flatten to (x,y)-only 42-element vectors */
    GestureFrame norm_template, norm_query;
    gesture_normalize_frame(template_frame, norm_template);
    gesture_normalize_frame(query_frame, norm_query);
    float template_flat[GESTURE_STATIC_DIM];
    float query_flat[GESTURE_STATIC_DIM];
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        template_flat[i * 2 + 0] = norm_template[i].x;
        template_flat[i * 2 + 1] = norm_template[i].y;
        query_flat[i * 2 + 0] = norm_query[i].x;
        query_flat[i * 2 + 1] = norm_query[i].y;
    }

    float score = gesture_cosine_similarity(template_flat, query_flat,
                                            GESTURE_STATIC_DIM);
    assert(fabsf(score - GOLDEN_STATIC_SCORE) < 1e-5f);
}

/* ------------------------------------------------------------------ */
/*  Dynamic golden: template vs. different query sequence              */
/* ------------------------------------------------------------------ */

static void test_dynamic_golden(void) {
    /* Build template and query sequences */
    GestureFrame template_seq[10];
    GestureFrame query_seq[12];
    _build_sequence(template_seq, 10, 0.01f, 0.0f);
    _build_sequence(query_seq, 12, 0.01f, 0.005f);

    DynamicRecognizer dr;
    dynamic_recognizer_init(&dr, 10.0f, 60);
    dynamic_recognizer_add_template(&dr, "golden_dynamic_template", template_seq, 10);

    /* Extract query motion vectors (matching Python + C internal layout) */
    int keypoints[GESTURE_DYNAMIC_KEYPOINTS] = {0, 4, 8, 12, 16};
    int dim = GESTURE_DYNAMIC_DIM;  /* 5 keypoints × 2 = 10 */
    int query_len = 11;             /* 12 frames → 11 motion vectors */
    float query_motion[GESTURE_MAX_TEMPLATE_FRAMES][GESTURE_DYNAMIC_DIM];

    for (int i = 1; i < 12; i++) {
        for (int k = 0; k < GESTURE_DYNAMIC_KEYPOINTS; k++) {
            int idx = keypoints[k];
            query_motion[i - 1][k * 2 + 0] = query_seq[i][idx].x - query_seq[i - 1][idx].x;
            query_motion[i - 1][k * 2 + 1] = query_seq[i][idx].y - query_seq[i - 1][idx].y;
        }
    }

    DynamicTemplate *t = &dr.templates[0];
    float dist = gesture_dtw_distance((float *)query_motion, query_len,
                                      (float *)t->vectors, t->frame_count, dim);
    float norm_dist = dist / (float)(query_len > t->frame_count ? query_len
                                                                : t->frame_count);

    assert(fabsf(norm_dist - GOLDEN_DYNAMIC_NORM_DIST) < 1e-4f);
}

/* ------------------------------------------------------------------ */
/*  Main                                                              */
/* ------------------------------------------------------------------ */

int main(void) {
    printf("test_golden\n");
    RUN_TEST(test_static_golden);
    RUN_TEST(test_dynamic_golden);
    return 0;
}
