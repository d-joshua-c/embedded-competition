#ifndef GESTURE_STORAGE_H
#define GESTURE_STORAGE_H

#include "gesture_core/recognizer.h"

/* Initialise the SD card filesystem and mount it. Formats the card if no
 * filesystem is present. Returns 0 on success, -1 on failure. */
int gesture_storage_init(void);

/* Scan a directory for .gst template files and load each into the
 * appropriate recognizer (static or dynamic based on stored mode).
 * Returns 0 on success, -1 on any I/O failure. */
int gesture_storage_load_templates(StaticRecognizer *sr, DynamicRecognizer *dr, const char *path);

/* Save one gesture template to a binary .gst file at the given path.
 * name is truncated to 63 chars internally. frame_count must be in
 * [1 .. GESTURE_MAX_TEMPLATE_FRAMES] for dynamic, or exactly 1 for static.
 * Returns 0 on success, -1 on failure (I/O, bad params). */
int gesture_storage_save_template(const char *path, const char *name, GestureMode mode,
                                  const GestureFrame *frames, int frame_count);

#endif
