/*
 * Unit tests for gesture recorder (sampling, buffer management, mode/phase).
 */

#include "test.h"
#include "gesture_core/recorder.h"
#include <assert.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/*  Helpers                                                            */
/* ------------------------------------------------------------------ */

/* Fill frame so its first landmark has .x = val  */
static void fill_frame(GestureFrame f, float val) {
    memset(f, 0, sizeof(GestureFrame));
    f[0].x = val;
}

/* ------------------------------------------------------------------ */
/*  Tests                                                              */
/* ------------------------------------------------------------------ */

static void test_init_defaults(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    assert(r.mode == GESTURE_MODE_STATIC);
    assert(r.phase == GESTURE_PHASE_RECOGNIZE);
    assert(r.state == GESTURE_RECORDER_IDLE);
    assert(r.frame_count == 0);
}

static void test_toggle_mode(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    assert(gesture_recorder_toggle_mode(&r) == GESTURE_MODE_DYNAMIC);
    assert(gesture_recorder_toggle_mode(&r) == GESTURE_MODE_STATIC);
}

static void test_toggle_phase(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    assert(gesture_recorder_toggle_phase(&r) == GESTURE_PHASE_RECORD);
    assert(gesture_recorder_toggle_phase(&r) == GESTURE_PHASE_RECOGNIZE);
}

/* Static recording returns only the LAST frame. */
static void test_static_recording(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.phase = GESTURE_PHASE_RECORD;             /* toggle from caller side */

    gesture_recorder_start(&r);
    GestureFrame f1;
    fill_frame(f1, 1.0f);
    gesture_recorder_feed_frame(&r, f1);
    GestureFrame f2;
    fill_frame(f2, 2.0f);
    gesture_recorder_feed_frame(&r, f2);
    GestureFrame f3;
    fill_frame(f3, 3.0f);
    gesture_recorder_feed_frame(&r, f3);

    GestureFrame out[10];
    int n = gesture_recorder_stop(&r, out, 10);
    assert(n == 1);                             /* only last frame */
    assert(out[0][0].x == 3.0f);
}

/* Dynamic recording returns ALL buffered frames. */
static void test_dynamic_recording(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.mode  = GESTURE_MODE_DYNAMIC;
    r.phase = GESTURE_PHASE_RECORD;

    gesture_recorder_start(&r);
    for (int i = 0; i < 5; i++) {
        GestureFrame f;
        fill_frame(f, (float)i);
        gesture_recorder_feed_frame(&r, f);
    }

    GestureFrame out[10];
    int n = gesture_recorder_stop(&r, out, 10);
    assert(n == 5);
    assert(out[0][0].x == 0.0f);
    assert(out[4][0].x == 4.0f);
}

/* start() is idempotent — second call is a no-op. */
static void test_start_idempotent(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.mode  = GESTURE_MODE_DYNAMIC;
    r.phase = GESTURE_PHASE_RECORD;

    gesture_recorder_start(&r);
    GestureFrame f1;
    fill_frame(f1, 1.0f);
    gesture_recorder_feed_frame(&r, f1);
    gesture_recorder_start(&r);                 /* should be a no-op */
    GestureFrame f2;
    fill_frame(f2, 2.0f);
    gesture_recorder_feed_frame(&r, f2);

    GestureFrame out[10];
    int n = gesture_recorder_stop(&r, out, 10);
    assert(n == 2);                             /* both frames preserved */
    assert(out[0][0].x == 1.0f);
    assert(out[1][0].x == 2.0f);
}

/* stop() when idle returns 0. */
static void test_stop_when_idle_returns_zero(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    GestureFrame out[10];
    assert(gesture_recorder_stop(&r, out, 10) == 0);
}

/* feed_frame is ignored when not recording. */
static void test_feed_when_idle_ignored(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    GestureFrame f;
    fill_frame(f, 1.0f);
    gesture_recorder_feed_frame(&r, f);
    assert(r.frame_count == 0);                 /* nothing recorded */
}

/* clear() resets to idle and discards frames. */
static void test_clear_discards_frames(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.mode  = GESTURE_MODE_DYNAMIC;
    r.phase = GESTURE_PHASE_RECORD;

    gesture_recorder_start(&r);
    GestureFrame f;
    fill_frame(f, 1.0f);
    gesture_recorder_feed_frame(&r, f);
    gesture_recorder_clear(&r);

    assert(r.state == GESTURE_RECORDER_IDLE);
    assert(r.frame_count == 0);

    /* stop now should return nothing */
    GestureFrame out[10];
    assert(gesture_recorder_stop(&r, out, 10) == 0);
}

/* Buffer overflow is silently rejected. */
static void test_buffer_overflow_ignored(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.mode  = GESTURE_MODE_DYNAMIC;
    r.phase = GESTURE_PHASE_RECORD;

    gesture_recorder_start(&r);
    for (int i = 0; i < GESTURE_RECORDER_MAX_FRAMES + 5; i++) {
        GestureFrame f;
        fill_frame(f, (float)i);
        gesture_recorder_feed_frame(&r, f);
    }
    assert(r.frame_count == GESTURE_RECORDER_MAX_FRAMES);
}

/* max_frames smaller than recorded count is clamped. */
static void test_stop_respects_max_frames(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.mode  = GESTURE_MODE_DYNAMIC;
    r.phase = GESTURE_PHASE_RECORD;

    gesture_recorder_start(&r);
    for (int i = 0; i < 10; i++) {
        GestureFrame f;
        fill_frame(f, (float)i);
        gesture_recorder_feed_frame(&r, f);
    }

    GestureFrame out[3];
    int n = gesture_recorder_stop(&r, out, 3);
    assert(n == 3);
    assert(out[0][0].x == 0.0f);
    assert(out[2][0].x == 2.0f);
}

/* Edge-case: stop with no frames recorded should return 0. */
static void test_static_zero_frames(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.phase = GESTURE_PHASE_RECORD;
    gesture_recorder_start(&r);
    GestureFrame out[10];
    int n = gesture_recorder_stop(&r, out, 10);
    assert(n == 0);
}

/* Edge-case: max_frames == 0 should return 0 (no room to copy). */
static void test_stop_max_frames_zero(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.phase = GESTURE_PHASE_RECORD;
    gesture_recorder_start(&r);
    GestureFrame f = {0};
    f[0].x = 1.0f;
    gesture_recorder_feed_frame(&r, f);
    GestureFrame out[10];
    int n = gesture_recorder_stop(&r, out, 0);
    assert(n == 0);
}

/* Edge-case: max_frames < frame_count in static mode clamps to 1. */
static void test_static_max_frames_clamping(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.phase = GESTURE_PHASE_RECORD;
    gesture_recorder_start(&r);
    GestureFrame f = {0};
    for (int i = 0; i < 5; i++) {
        f[0].x = (float)i;
        gesture_recorder_feed_frame(&r, f);
    }
    GestureFrame out[10];
    int n = gesture_recorder_stop(&r, out, 3);  /* max_frames < frame_count */
    assert(n == 1);  /* static mode always returns 1 frame */
    assert(out[0][0].x == 4.0f);  /* last frame */
}

/* ------------------------------------------------------------------ */
/*  Main                                                                */
/* ------------------------------------------------------------------ */

int main(void) {
    printf("test_recorder\n");

    RUN_TEST(test_init_defaults);
    RUN_TEST(test_toggle_mode);
    RUN_TEST(test_toggle_phase);
    RUN_TEST(test_static_recording);
    RUN_TEST(test_dynamic_recording);
    RUN_TEST(test_start_idempotent);
    RUN_TEST(test_stop_when_idle_returns_zero);
    RUN_TEST(test_feed_when_idle_ignored);
    RUN_TEST(test_clear_discards_frames);
    RUN_TEST(test_buffer_overflow_ignored);
    RUN_TEST(test_stop_respects_max_frames);
    RUN_TEST(test_static_zero_frames);
    RUN_TEST(test_stop_max_frames_zero);
    RUN_TEST(test_static_max_frames_clamping);

    return 0;
}
