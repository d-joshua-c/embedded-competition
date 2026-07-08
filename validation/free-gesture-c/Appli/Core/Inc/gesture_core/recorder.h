#ifndef GESTURE_RECORDER_H
#define GESTURE_RECORDER_H

#include "gesture_core/types.h"

/*
 * Max frames buffered during a single recording session.
 * At e.g. 30 fps this gives ~2 seconds of gesture data.
 */
#define GESTURE_RECORDER_MAX_FRAMES 60

/*
 * GestureRecorder — circular (or rather linear) buffer + mode/phase/state
 * machine for recording hand landmark sequences.
 *
 * State machine:
 *   IDLE  --start()--> RECORDING
 *   RECORDING --stop()--> IDLE
 *   (start() is idempotent when already RECORDING)
 */
typedef struct {
    GestureMode         mode;       /* STATIC or DYNAMIC                */
    GesturePhase        phase;      /* RECORD or RECOGNIZE              */
    GestureRecorderState state;     /* IDLE or RECORDING                */
    GestureFrame        buffer[GESTURE_RECORDER_MAX_FRAMES];
    int                 frame_count;
} GestureRecorder;

/* Initialise all fields to defaults (MODE_STATIC, PHASE_RECOGNIZE, IDLE). */
void gesture_recorder_init(GestureRecorder *r);

/* Toggle between STATIC ↔ DYNAMIC; returns the new mode. */
GestureMode gesture_recorder_toggle_mode(GestureRecorder *r);

/* Toggle between RECORD ↔ RECOGNIZE; returns the new phase. */
GesturePhase gesture_recorder_toggle_phase(GestureRecorder *r);

/* Begin recording: reset frame_count, transition to RECORDING state. */
void gesture_recorder_start(GestureRecorder *r);

/*
 * Append one frame to the internal buffer.
 * Silently ignored when not in RECORDING state or buffer is full.
 */
void gesture_recorder_feed_frame(GestureRecorder *r, const GestureFrame frame);

/*
 * Stop recording, copy captured frames to out_frames, return the count.
 * In STATIC mode only the *last* frame is returned (n = 1 if any recorded).
 * Resets internal frame_count back to 0.
 */
int gesture_recorder_stop(GestureRecorder *r, GestureFrame *out_frames, int max_frames);

/* Reset state to IDLE and discard any buffered frames (no copy). */
void gesture_recorder_clear(GestureRecorder *r);

#endif
