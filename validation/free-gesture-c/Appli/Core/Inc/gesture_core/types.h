#ifndef GESTURE_TYPES_H
#define GESTURE_TYPES_H

#include <stdint.h>

#define GESTURE_LANDMARK_COUNT 21

/* Named indices for specific landmarks used in normalization */
#define GESTURE_WRIST_INDEX       0
#define GESTURE_MIDDLE_MCP_INDEX  9

typedef struct {
    float x;
    float y;
    float z;
} GesturePoint;

typedef GesturePoint GestureFrame[GESTURE_LANDMARK_COUNT];

typedef enum {
    GESTURE_MODE_STATIC = 0,
    GESTURE_MODE_DYNAMIC = 1
} GestureMode;

typedef enum {
    GESTURE_PHASE_RECORD = 0,
    GESTURE_PHASE_RECOGNIZE = 1
} GesturePhase;

typedef enum {
    GESTURE_RECORDER_IDLE = 0,
    GESTURE_RECORDER_RECORDING = 1
} GestureRecorderState;

#endif
