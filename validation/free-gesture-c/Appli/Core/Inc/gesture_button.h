/**
  ******************************************************************************
  * @file    gesture_button.h
  * @brief   Button polling module: reads KEY0/KEY1/KEY2 with software debounce
  *          and reports rising-edge events.
  ******************************************************************************
  */
#ifndef GESTURE_BUTTON_H
#define GESTURE_BUTTON_H

#include <stdint.h>

/* Event bits — exactly one bit per button, caller OR's them */
#define GESTURE_BUTTON_EVT_MODE   (1U << 0)  /* KEY0: toggle STATIC/DYNAMIC */
#define GESTURE_BUTTON_EVT_PHASE  (1U << 1)  /* KEY1: toggle RECORD/RECOGNIZE */
#define GESTURE_BUTTON_EVT_RECORD (1U << 2)  /* KEY2: start/stop recording */

/** Initialize button polling.
 *  Enables GPIO clocks and configures KEY0(PC6), KEY1(PD1), KEY2(PG11)
 *  as input with pull-up (active-low).
 */
void gesture_button_init(void);

/** Poll buttons and return event bits for any rising-edge presses.
 *  @param  events  [out] bitmask of GESTURE_BUTTON_EVT_* flags set since last
 *                  poll.  Pass NULL if you only need the return value.
 *  @return 0 on success, -1 on error.
 */
int gesture_button_poll(uint32_t *events);

#endif /* GESTURE_BUTTON_H */
