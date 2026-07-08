#ifndef GESTURE_LANDMARKS_H
#define GESTURE_LANDMARKS_H

#include "gesture_core/types.h"

#define GESTURE_VALUES_COUNT (GESTURE_LANDMARK_COUNT * 3)

int gesture_frame_to_list(const GestureFrame frame, float out[GESTURE_VALUES_COUNT]);
int gesture_frame_from_list(const float values[GESTURE_VALUES_COUNT], GestureFrame out);
float gesture_distance_between(const GesturePoint *a, const GesturePoint *b);
float gesture_scale(const GestureFrame frame);
int gesture_normalize_frame(const GestureFrame frame, GestureFrame out);

#endif
