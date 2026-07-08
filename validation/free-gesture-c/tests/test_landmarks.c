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

int main(void) {
    printf("test_landmarks\n");
    RUN_TEST(test_frame_to_list_roundtrip);
    RUN_TEST(test_normalize_frame);
    RUN_TEST(test_normalize_zero_scale_fails);
    return 0;
}
