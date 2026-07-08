#ifndef GESTURE_STORAGE_H
#define GESTURE_STORAGE_H

#include "gesture_core/recognizer.h"

int gesture_storage_init(void);
int gesture_storage_load_templates(StaticRecognizer *sr, DynamicRecognizer *dr, const char *path);
int gesture_storage_save_template(const char *path, const char *name, GestureMode mode,
                                  const GestureFrame *frames, int frame_count);

#endif
