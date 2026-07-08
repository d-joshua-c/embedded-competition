#include "test.h"
#include "gesture_core/landmarks.h"
#include <assert.h>
#include <math.h>

static void test_frame_to_list_roundtrip(void) {
    GestureFrame frame = {0};
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        frame[i].x = (float)i;
        frame[i].y = (float)(i + 1);
        frame[i].z = (float)(i + 2);
    }
    float values[GESTURE_VALUES_COUNT];
    GestureFrame out = {0};
    assert(gesture_frame_to_list(frame, values) == 0);
    assert(gesture_frame_from_list(values, out) == 0);
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        assert(fabsf(out[i].x - frame[i].x) < 1e-6f);
        assert(fabsf(out[i].y - frame[i].y) < 1e-6f);
        assert(fabsf(out[i].z - frame[i].z) < 1e-6f);
    }
}

static void test_normalize_frame(void) {
    GestureFrame frame = {0};
    frame[0].x = 0.0f; frame[0].y = 0.0f;
    frame[9].x = 0.1f; frame[9].y = 0.0f;
    frame[8].x = 0.2f; frame[8].y = 0.0f;
    /* Set non-zero z values to verify they are discarded in output */
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        frame[i].z = 1.0f;
    }
    GestureFrame out = {0};
    assert(gesture_normalize_frame(frame, out) == 0);
    assert(fabsf(out[0].x) < 1e-6f && fabsf(out[0].y) < 1e-6f);
    assert(fabsf(out[9].x - 1.0f) < 1e-6f && fabsf(out[9].y) < 1e-6f);
    assert(fabsf(out[8].x - 2.0f) < 1e-6f && fabsf(out[8].y) < 1e-6f);
    /* z should be zeroed — output is 2D normalized representation */
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        assert(out[i].z == 0.0f);
    }
}

static void test_normalize_zero_scale_fails(void) {
    /* When wrist and middle MCP are coincident, scale is 0 → must fail */
    GestureFrame frame = {0};
    frame[GESTURE_WRIST_INDEX].x = 0.5f; frame[GESTURE_WRIST_INDEX].y = 0.5f;
    frame[GESTURE_MIDDLE_MCP_INDEX].x = 0.5f; frame[GESTURE_MIDDLE_MCP_INDEX].y = 0.5f;
    GestureFrame out = {0};
    assert(gesture_normalize_frame(frame, out) == -1);
}

/* ------------------------------------------------------------------ */
/*  Edge-case: all-zero frame                                          */
/* ------------------------------------------------------------------ */
static void test_normalize_all_zero_frame(void) {
    /* Every point is (0,0,0) → wrist and middle MCP coincide → scale = 0 → return -1 */
    GestureFrame frame = {0};
    GestureFrame out = {0};
    assert(gesture_normalize_frame(frame, out) == -1);
}

/* ------------------------------------------------------------------ */
/*  Edge-case: negative coordinates                                    */
/* ------------------------------------------------------------------ */
static void test_normalize_negative_coords(void) {
    /* Negative coordinates should not cause crashes; normalization
       subtracts wrist so output is relative regardless of sign. */
    GestureFrame frame = {0};
    frame[GESTURE_WRIST_INDEX].x = -1.0f;       frame[GESTURE_WRIST_INDEX].y = -2.0f;
    frame[GESTURE_MIDDLE_MCP_INDEX].x = -1.5f;   frame[GESTURE_MIDDLE_MCP_INDEX].y = -2.5f;
    frame[8].x = -1.2f;                           frame[8].y = -2.4f;
    GestureFrame out = {0};
    assert(gesture_normalize_frame(frame, out) == 0);
    /* Wrist lands at origin */
    assert(fabsf(out[GESTURE_WRIST_INDEX].x) < 1e-6f);
    assert(fabsf(out[GESTURE_WRIST_INDEX].y) < 1e-6f);
    /* Output is 2D, z must be zero */
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        assert(out[i].z == 0.0f);
    }
}

/* ------------------------------------------------------------------ */
/*  Edge-case: all landmarks identical (still zero scale)              */
/* ------------------------------------------------------------------ */
static void test_normalize_all_identical(void) {
    /* All points at (1,1,1) → wrist=MCP → scale=0 → return -1 */
    GestureFrame frame = {0};
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        frame[i].x = 1.0f;
        frame[i].y = 1.0f;
        frame[i].z = 1.0f;
    }
    GestureFrame out = {0};
    assert(gesture_normalize_frame(frame, out) == -1);
}

/* ------------------------------------------------------------------ */
/*  NULL pointer — not tested: the landmarks API takes value arrays    */
/*  (GestureFrame / float[]), not deferred pointers designed to        */
/*  accept NULL.  Passing NULL would dereference-null and crash —      */
/*  upper layer callers are responsible for providing valid data.      */
/* ------------------------------------------------------------------ */

int main(void) {
    printf("test_landmarks\n");
    RUN_TEST(test_frame_to_list_roundtrip);
    RUN_TEST(test_normalize_frame);
    RUN_TEST(test_normalize_zero_scale_fails);
    RUN_TEST(test_normalize_all_zero_frame);
    RUN_TEST(test_normalize_negative_coords);
    RUN_TEST(test_normalize_all_identical);
    return 0;
}
