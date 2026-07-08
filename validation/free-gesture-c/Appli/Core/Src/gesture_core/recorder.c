#include "gesture_core/recorder.h"
#include <string.h>

/* ------------------------------------------------------------------ */
/*  Public API                                                         */
/* ------------------------------------------------------------------ */

void gesture_recorder_init(GestureRecorder *r) {
    r->mode = GESTURE_MODE_STATIC;
    /*
     * Embedded device boots into RECOGNIZE mode so it can act immediately;
     * Python validation defaults to RECORD for first-time setup.
     */
    r->phase       = GESTURE_PHASE_RECOGNIZE;
    r->state       = GESTURE_RECORDER_IDLE;
    r->frame_count = 0;
}

GestureMode gesture_recorder_toggle_mode(GestureRecorder *r) {
    r->mode = (r->mode == GESTURE_MODE_STATIC)
                  ? GESTURE_MODE_DYNAMIC
                  : GESTURE_MODE_STATIC;
    return r->mode;
}

GesturePhase gesture_recorder_toggle_phase(GestureRecorder *r) {
    r->phase = (r->phase == GESTURE_PHASE_RECORD)
                   ? GESTURE_PHASE_RECOGNIZE
                   : GESTURE_PHASE_RECORD;
    return r->phase;
}

void gesture_recorder_start(GestureRecorder *r) {
    if (r->state == GESTURE_RECORDER_RECORDING) return;
    r->state       = GESTURE_RECORDER_RECORDING;
    r->frame_count = 0;
}

void gesture_recorder_feed_frame(GestureRecorder *r, const GestureFrame frame) {
    if (r->state != GESTURE_RECORDER_RECORDING) return;
    if (r->frame_count >= GESTURE_RECORDER_MAX_FRAMES) return;

    /* frame decays to const GesturePoint* — copy whole landmark array */
    memcpy(&r->buffer[r->frame_count], frame, sizeof(GestureFrame));
    r->frame_count++;
}

int gesture_recorder_stop(GestureRecorder *r, GestureFrame *out_frames, int max_frames) {
    if (r->state != GESTURE_RECORDER_RECORDING) return 0;

    if (out_frames == NULL) {
        r->frame_count = 0;
        r->state       = GESTURE_RECORDER_IDLE;
        return 0;
    }

    r->state = GESTURE_RECORDER_IDLE;

    int n = r->frame_count;
    if (n > max_frames) n = max_frames;

    /* STATIC mode: only the last frame matters */
    if (r->mode == GESTURE_MODE_STATIC && n > 0) {
        n = 1;
        memcpy(out_frames[0], r->buffer[r->frame_count - 1], sizeof(GestureFrame));
    } else {
        for (int i = 0; i < n; i++) {
            memcpy(out_frames[i], r->buffer[i], sizeof(GestureFrame));
        }
    }

    r->frame_count = 0;
    return n;
}

void gesture_recorder_clear(GestureRecorder *r) {
    r->state       = GESTURE_RECORDER_IDLE;
    r->frame_count = 0;
}
