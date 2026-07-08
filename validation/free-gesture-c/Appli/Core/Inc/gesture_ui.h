/**
 * @file        gesture_ui.h
 * @brief       UI and feedback module for gesture recognition
 * @note        Provides LCD status display, LED, and buzzer feedback.
 *              Uses UTIL_LCD foreground layer (layer 1) for text overlay;
 *              LED0 (PG10, active-low) and BEEP (PD3, active-high) for
 *              physical feedback.
 *
 *              Callers set state via gesture_ui_set_*() functions, then
 *              call gesture_ui_redraw() once per frame to render everything
 *              into a single buffer and commit once, avoiding flicker from
 *              the double-buffered FG layer.
 */

#ifndef GESTURE_UI_H
#define GESTURE_UI_H

#include "gesture_core/types.h"

/** Initialize UI (clear screen, LEDs, buzzer).
 *  @note Must be called after app_lcd_init() has configured the FG layer.
 */
void gesture_ui_init(void);

/** Store the current mode/phase/status for the next redraw. */
void gesture_ui_set_state(GestureMode mode, GesturePhase phase,
                          const char *label, float score, int recording);

/** Store a short message to display on the next redraw. Pass NULL to clear. */
void gesture_ui_set_message(const char *msg);

/** Store the recording frame count for the next redraw. */
void gesture_ui_set_recording_count(int frames);

/** Redraw the entire FG overlay and commit it to the display.
 *  Call once per frame from the display thread.
 */
void gesture_ui_redraw(void);

/** Short success feedback (LED + optional buzzer). */
void gesture_ui_feedback_ok(void);

/** Recording start/stop feedback. */
void gesture_ui_feedback_record(void);

/** Error feedback. */
void gesture_ui_feedback_error(void);

#endif /* GESTURE_UI_H */
