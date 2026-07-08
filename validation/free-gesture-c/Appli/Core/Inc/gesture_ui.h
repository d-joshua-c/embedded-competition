/**
 * @file        gesture_ui.h
 * @brief       UI and feedback module for gesture recognition
 * @note        Provides LCD status display, LED, and buzzer feedback.
 *              Uses UTIL_LCD foreground layer (layer 1) for text overlay;
 *              LED0 (PG10, active-low) and BEEP (PD3, active-high) for
 *              physical feedback.
 */

#ifndef GESTURE_UI_H
#define GESTURE_UI_H

#include "gesture_core/types.h"

/** Initialize UI: clear FG layer, ensure LED + buzzer are off. */
void gesture_ui_init(void);

/** Display the main mode/phase/status line.
 *  @param mode   Current recognition mode (STATIC or DYNAMIC).
 *  @param phase  Current phase (RECORD or RECOGNIZE).
 *  @param label  Matched template name, or NULL if no match.
 *  @param score  Recognition score (0.0–1.0); ignored if label is NULL.
 *  @param recording Non-zero when recording is active.
 */
void gesture_ui_show_state(GestureMode mode, GesturePhase phase,
                           const char *label, float score, int recording);

/** Display a short message, e.g. "Template saved" or "No templates". */
void gesture_ui_show_message(const char *msg);

/** Display frame count during recording. */
void gesture_ui_show_recording_count(int frames);

/** Short success feedback (LED pulse + optional buzzer). */
void gesture_ui_feedback_ok(void);

/** Recording start/stop feedback. */
void gesture_ui_feedback_record(void);

/** Error feedback. */
void gesture_ui_feedback_error(void);

#endif /* GESTURE_UI_H */
