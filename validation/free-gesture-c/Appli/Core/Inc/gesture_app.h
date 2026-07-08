#ifndef GESTURE_APP_H
#define GESTURE_APP_H

#include "gesture_core/types.h"
#include "ld.h"  /* ld_point_t from 995 hand landmarks */

/** Initialize recognizers, recorder, storage, UI, and buttons.
 *  Loads templates from SD NAND.
 *  Returns 0 on success, -1 on error.
 */
int gesture_app_init(void);

/** Process one frame of landmarks from the NN pipeline.
 *  Mirrors x, feeds recorder if recording, runs recognition if recognizing.
 */
void gesture_app_process_landmarks(const ld_point_t *ld_landmarks);

/** Poll buttons and update application state (mode, phase, recording). */
void gesture_app_poll_buttons(void);

/** Render the UI overlay and commit to the display.
 *  Must be called from the display thread after the existing 995 draw work.
 */
void gesture_app_redraw(void);

#endif /* GESTURE_APP_H */
