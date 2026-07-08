#ifndef GESTURE_RECOGNIZER_H
#define GESTURE_RECOGNIZER_H

#include "gesture_core/types.h"

#define GESTURE_MAX_TEMPLATES 20
#define GESTURE_MAX_TEMPLATE_FRAMES 60
#define GESTURE_DYNAMIC_KEYPOINTS 5
#define GESTURE_DYNAMIC_DIM (GESTURE_DYNAMIC_KEYPOINTS * 2)
#define GESTURE_STATIC_DIM (GESTURE_LANDMARK_COUNT * 2)

typedef struct {
    char name[64];
    float vector[GESTURE_STATIC_DIM];  /* 21 landmarks * 2 (x,y) */
} StaticTemplate;

typedef struct {
    char name[64];
    int frame_count;  /* number of motion-vector frames, <= GESTURE_MAX_TEMPLATE_FRAMES */
    float vectors[GESTURE_MAX_TEMPLATE_FRAMES][GESTURE_DYNAMIC_DIM];
} DynamicTemplate;

typedef struct {
    StaticTemplate templates[GESTURE_MAX_TEMPLATES];
    int count;
    float threshold;
} StaticRecognizer;

typedef struct {
    DynamicTemplate templates[GESTURE_MAX_TEMPLATES];
    int count;
    float threshold;
    int max_frames;
    int keypoints[GESTURE_DYNAMIC_KEYPOINTS];
} DynamicRecognizer;

void static_recognizer_init(StaticRecognizer *r, float threshold);
int static_recognizer_add_template(StaticRecognizer *r, const char *name, const GestureFrame frame);
const char *static_recognizer_recognize(StaticRecognizer *r, const GestureFrame frame);
void static_recognizer_clear(StaticRecognizer *r);

void dynamic_recognizer_init(DynamicRecognizer *r, float threshold, int max_frames);
int dynamic_recognizer_add_template(DynamicRecognizer *r, const char *name, const GestureFrame *frames, int frame_count);
const char *dynamic_recognizer_recognize(DynamicRecognizer *r, const GestureFrame *frames, int frame_count);
void dynamic_recognizer_clear(DynamicRecognizer *r);

/* Exposed for golden-reference testing */
float gesture_cosine_similarity(const float *a, const float *b, int n);
float gesture_dtw_distance(const float *seq_a, int n, const float *seq_b, int m, int dim);

#endif
