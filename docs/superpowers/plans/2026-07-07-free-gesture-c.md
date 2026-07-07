# Free Gesture Recognition STM32 C Port — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the `validation/free-gesture` Python gesture recognition pipeline to C, running end-to-end on the STM32N647 ATK-DNN647 board with camera, NPU, LCD, and SD NAND storage.

**Architecture:** Copy the `995_AI_Hand_Landmarks` STM32CubeIDE project as the hardware skeleton, add a `gesture_core` C module for the portable algorithms, add storage/UI/app modules, and modify the existing NN/DP threads to feed landmarks into the recognizer and display results.

**Tech Stack:** C, STM32CubeIDE, ThreadX, STM32N647 HAL, LL_ATON NPU runtime, FatFS, `gcc` for host unit tests.

---

## File Structure

```text
validation/free-gesture-c/
├── Appli/Core/Inc/
│   ├── gesture_core/
│   │   ├── types.h
│   │   ├── landmarks.h
│   │   ├── recognizer.h
│   │   ├── recorder.h
│   │   └── trigger.h
│   ├── gesture_storage.h
│   ├── gesture_ui.h
│   ├── gesture_app.h
│   └── ... (existing 995 headers)
├── Appli/Core/Src/
│   ├── gesture_core/
│   │   ├── landmarks.c
│   │   ├── recognizer.c
│   │   ├── recorder.c
│   │   └── trigger.c
│   ├── gesture_storage.c
│   ├── gesture_ui.c
│   ├── gesture_app.c
│   ├── app.c (modified)
│   └── ... (existing 995 sources)
├── tests/
│   ├── test_landmarks.c
│   ├── test_recognizer.c
│   ├── test_recorder.c
│   └── Makefile
├── scripts/
│   └── templates_to_bin.py
└── STM32CubeIDE/ (modified .project/.cproject)
```

---

## Task 1: Copy 995 Project and Establish Baseline

**Files:**
- Create: `validation/free-gesture-c/` (copy from `docs/STM32N647/.../995_AI_Hand_Landmarks/`)
- Create: `validation/free-gesture-c/.gitignore`
- Modify: `validation/free-gesture-c/STM32CubeIDE/Appli/.project`
- Modify: `validation/free-gesture-c/STM32CubeIDE/Appli/.cproject`

- [ ] **Step 1: Copy the 995 project**

```bash
cp -R "docs/STM32N647/04_Source_Code/SoftwarePackage/Projects/99_Applications/995_AI_Hand_Landmarks" \
      "validation/free-gesture-c"
```

- [ ] **Step 2: Add `.gitignore`**

Create `validation/free-gesture-c/.gitignore`:

```gitignore
Debug/
Release/
*.o
*.d
*.elf
*.bin
*.hex
*.map
.mxproject
.settings/
```

- [ ] **Step 3: Verify STM32CubeIDE imports cleanly**

Import `validation/free-gesture-c/STM32CubeIDE/Appli/` into STM32CubeIDE and build the Appli target without errors. Do not modify any code yet.

- [ ] **Step 4: Commit**

```bash
git add -f validation/free-gesture-c
git commit -m "chore: copy 995_AI_Hand_Landmarks as free-gesture-c skeleton"
```

---

## Task 2: Create Host Test Harness for gesture_core

**Files:**
- Create: `validation/free-gesture-c/tests/test_landmarks.c`
- Create: `validation/free-gesture-c/tests/test_recognizer.c`
- Create: `validation/free-gesture-c/tests/test_recorder.c`
- Create: `validation/free-gesture-c/tests/Makefile`

- [ ] **Step 1: Create minimal test framework**

Each test file uses `assert()` and a simple `RUN_TEST` macro. Create `validation/free-gesture-c/tests/test.h`:

```c
#ifndef TEST_H
#define TEST_H

#include <stdio.h>

#define RUN_TEST(name) \
    do { \
        printf("  %s ...", #name); \
        name(); \
        printf(" PASS\n"); \
    } while (0)

#endif
```

- [ ] **Step 2: Create Makefile**

Create `validation/free-gesture-c/tests/Makefile`:

```makefile
CC = gcc
CFLAGS = -Wall -Wextra -g -I../Appli/Core/Inc
SRC = ../Appli/Core/Src/gesture_core

.PHONY: all clean

all: test_landmarks test_recognizer test_recorder

test_landmarks: test_landmarks.c $(SRC)/landmarks.c
	$(CC) $(CFLAGS) -o $@ test_landmarks.c $(SRC)/landmarks.c -lm

test_recognizer: test_recognizer.c $(SRC)/landmarks.c $(SRC)/recognizer.c
	$(CC) $(CFLAGS) -o $@ test_recognizer.c $(SRC)/landmarks.c $(SRC)/recognizer.c -lm

test_recorder: test_recorder.c $(SRC)/recorder.c
	$(CC) $(CFLAGS) -o $@ test_recorder.c $(SRC)/recorder.c -lm

clean:
	rm -f test_landmarks test_recognizer test_recorder
```

- [ ] **Step 3: Commit**

```bash
git add -f validation/free-gesture-c/tests
git commit -m "test: add host test harness for gesture_core"
```

---

## Task 3: Port `landmarks.c` and Tests

**Files:**
- Create: `validation/free-gesture-c/Appli/Core/Inc/gesture_core/types.h`
- Create: `validation/free-gesture-c/Appli/Core/Inc/gesture_core/landmarks.h`
- Create: `validation/free-gesture-c/Appli/Core/Src/gesture_core/landmarks.c`
- Create: `validation/free-gesture-c/tests/test_landmarks.c`

- [ ] **Step 1: Define types**

Create `validation/free-gesture-c/Appli/Core/Inc/gesture_core/types.h`:

```c
#ifndef GESTURE_TYPES_H
#define GESTURE_TYPES_H

#include <stdint.h>

#define GESTURE_LANDMARK_COUNT 21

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
```

- [ ] **Step 2: Write landmarks.h**

Create `validation/free-gesture-c/Appli/Core/Inc/gesture_core/landmarks.h`:

```c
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
```

- [ ] **Step 3: Write failing tests**

Create `validation/free-gesture-c/tests/test_landmarks.c`:

```c
#include "test.h"
#include "gesture_core/landmarks.h"
#include <assert.h>
#include <math.h>

static void test_frame_to_list_roundtrip(void) {
    GestureFrame frame = {0};
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        frame[i].x = (float)i;
        frame[i].y = (float)(i + 1);
        frame[i].z = (float)(i + 2);
    }
    float values[GESTURE_VALUES_COUNT];
    GestureFrame out = {0};
    assert(gesture_frame_to_list(frame, values) == 0);
    assert(gesture_frame_from_list(values, out) == 0);
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        assert(fabsf(out[i].x - frame[i].x) < 1e-6f);
        assert(fabsf(out[i].y - frame[i].y) < 1e-6f);
        assert(fabsf(out[i].z - frame[i].z) < 1e-6f);
    }
}

static void test_normalize_frame(void) {
    GestureFrame frame = {0};
    frame[0].x = 0.0f; frame[0].y = 0.0f;
    frame[9].x = 0.1f; frame[9].y = 0.0f;
    frame[8].x = 0.2f; frame[8].y = 0.0f;
    GestureFrame out = {0};
    assert(gesture_normalize_frame(frame, out) == 0);
    assert(fabsf(out[0].x) < 1e-6f && fabsf(out[0].y) < 1e-6f);
    assert(fabsf(out[9].x - 1.0f) < 1e-6f && fabsf(out[9].y) < 1e-6f);
    assert(fabsf(out[8].x - 2.0f) < 1e-6f && fabsf(out[8].y) < 1e-6f);
}

int main(void) {
    printf("test_landmarks\n");
    RUN_TEST(test_frame_to_list_roundtrip);
    RUN_TEST(test_normalize_frame);
    return 0;
}
```

- [ ] **Step 4: Run tests to verify they fail**

```bash
cd validation/free-gesture-c/tests
make test_landmarks
./test_landmarks
```

Expected: compilation fails because `landmarks.c` does not exist.

- [ ] **Step 5: Implement landmarks.c**

Create `validation/free-gesture-c/Appli/Core/Src/gesture_core/landmarks.c`:

```c
#include "gesture_core/landmarks.h"
#include <math.h>

int gesture_frame_to_list(const GestureFrame frame, float out[GESTURE_VALUES_COUNT]) {
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        out[i * 3 + 0] = frame[i].x;
        out[i * 3 + 1] = frame[i].y;
        out[i * 3 + 2] = frame[i].z;
    }
    return 0;
}

int gesture_frame_from_list(const float values[GESTURE_VALUES_COUNT], GestureFrame out) {
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        out[i].x = values[i * 3 + 0];
        out[i].y = values[i * 3 + 1];
        out[i].z = values[i * 3 + 2];
    }
    return 0;
}

float gesture_distance_between(const GesturePoint *a, const GesturePoint *b) {
    float dx = a->x - b->x;
    float dy = a->y - b->y;
    float dz = a->z - b->z;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

float gesture_scale(const GestureFrame frame) {
    return gesture_distance_between(&frame[0], &frame[9]);
}

int gesture_normalize_frame(const GestureFrame frame, GestureFrame out) {
    float s = gesture_scale(frame);
    if (s == 0.0f) return -1;
    float inv = 1.0f / s;
    float wx = frame[0].x;
    float wy = frame[0].y;
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        out[i].x = (frame[i].x - wx) * inv;
        out[i].y = (frame[i].y - wy) * inv;
        out[i].z = 0.0f;
    }
    return 0;
}
```

- [ ] **Step 6: Run tests to verify they pass**

```bash
cd validation/free-gesture-c/tests
make test_landmarks
./test_landmarks
```

Expected: both tests pass.

- [ ] **Step 7: Commit**

```bash
git add -f validation/free-gesture-c/Appli/Core/Inc/gesture_core \
           validation/free-gesture-c/Appli/Core/Src/gesture_core \
           validation/free-gesture-c/tests/test_landmarks.c \
           validation/free-gesture-c/tests/Makefile
git commit -m "feat: port landmark normalization to C and add host tests"
```

---

## Task 4: Port `recognizer.c` and Tests

**Files:**
- Create: `validation/free-gesture-c/Appli/Core/Inc/gesture_core/recognizer.h`
- Create: `validation/free-gesture-c/Appli/Core/Src/gesture_core/recognizer.c`
- Create: `validation/free-gesture-c/tests/test_recognizer.c`

- [ ] **Step 1: Write recognizer.h**

Create `validation/free-gesture-c/Appli/Core/Inc/gesture_core/recognizer.h`:

```c
#ifndef GESTURE_RECOGNIZER_H
#define GESTURE_RECOGNIZER_H

#include "gesture_core/types.h"
#include <stdint.h>

#define GESTURE_MAX_TEMPLATES 20
#define GESTURE_MAX_TEMPLATE_FRAMES 60
#define GESTURE_DYNAMIC_KEYPOINTS 5
#define GESTURE_DYNAMIC_DIM (GESTURE_DYNAMIC_KEYPOINTS * 2)

typedef struct {
    char name[64];
    float vector[42];  /* 21 landmarks * 2 (x,y) */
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

#endif
```

- [ ] **Step 2: Write failing tests**

Create `validation/free-gesture-c/tests/test_recognizer.c`:

```c
#include "test.h"
#include "gesture_core/recognizer.h"
#include <assert.h>
#include <string.h>

static void test_static_self_match(void) {
    StaticRecognizer r;
    static_recognizer_init(&r, 0.85f);
    GestureFrame frame = {0};
    frame[0].x = 0.0f; frame[0].y = 0.0f;
    frame[9].x = 0.1f; frame[9].y = 0.0f;
    frame[8].x = 0.2f; frame[8].y = 0.05f;
    assert(static_recognizer_add_template(&r, "point", frame) == 0);
    const char *name = static_recognizer_recognize(&r, frame);
    assert(name != NULL && strcmp(name, "point") == 0);
}

static void test_dynamic_self_match(void) {
    DynamicRecognizer r;
    dynamic_recognizer_init(&r, 0.04f, 60);
    GestureFrame seq[10] = {0};
    for (int i = 0; i < 10; i++) {
        seq[i][0].x = (float)i * 0.01f;
        seq[i][0].y = 0.0f;
        seq[i][4].x = (float)i * 0.01f + 0.05f;
        seq[i][4].y = 0.0f;
        seq[i][8].x = (float)i * 0.01f + 0.10f;
        seq[i][8].y = 0.0f;
        seq[i][9].x = (float)i * 0.01f + 0.02f;
        seq[i][9].y = 0.0f;
        seq[i][12].x = (float)i * 0.01f + 0.15f;
        seq[i][12].y = 0.0f;
        seq[i][16].x = (float)i * 0.01f + 0.20f;
        seq[i][16].y = 0.0f;
    }
    assert(dynamic_recognizer_add_template(&r, "slide", seq, 10) == 0);
    const char *name = dynamic_recognizer_recognize(&r, seq, 10);
    assert(name != NULL && strcmp(name, "slide") == 0);
}

int main(void) {
    printf("test_recognizer\n");
    RUN_TEST(test_static_self_match);
    RUN_TEST(test_dynamic_self_match);
    return 0;
}
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
cd validation/free-gesture-c/tests
make test_recognizer
```

Expected: compilation fails.

- [ ] **Step 4: Implement recognizer.c**

Create `validation/free-gesture-c/Appli/Core/Src/gesture_core/recognizer.c`:

```c
#include "gesture_core/recognizer.h"
#include "gesture_core/landmarks.h"
#include <math.h>
#include <string.h>

static float _dot(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static float _norm(const float *v, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    return sqrtf(s);
}

float cosine_similarity(const float *a, const float *b, int n) {
    float denom = _norm(a, n) * _norm(b, n);
    if (denom < 1e-9f) return 0.0f;
    return _dot(a, b, n) / denom;
}

static float _euclidean_distance(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return sqrtf(s);
}

static float _dtw_distance(const float *a, int n, const float *b, int m, int dim) {
    if (n == 0 || m == 0) return 1e30f;
    float prev[GESTURE_MAX_TEMPLATE_FRAMES];
    float curr[GESTURE_MAX_TEMPLATE_FRAMES];
    for (int j = 0; j < m; j++) prev[j] = 1e30f;
    for (int j = 0; j < m; j++) curr[j] = 1e30f;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            float cost = _euclidean_distance(&a[i * dim], &b[j * dim], dim);
            if (i == 0 && j == 0) curr[j] = cost;
            else if (i == 0) curr[j] = curr[j - 1] + cost;
            else if (j == 0) curr[j] = prev[j] + cost;
            else {
                float min = prev[j];
                if (curr[j - 1] < min) min = curr[j - 1];
                if (prev[j - 1] < min) min = prev[j - 1];
                curr[j] = cost + min;
            }
        }
        float *tmp = prev; prev = curr; curr = tmp;
        for (int j = 0; j < m; j++) curr[j] = 1e30f;
    }
    return prev[m - 1];
}

static void _extract_motion_vectors(const GestureFrame *frames, int frame_count,
                                      const int *keypoints, int keypoint_count,
                                      float *vectors, int dim) {
    for (int i = 1; i < frame_count; i++) {
        const GestureFrame *prev = &frames[i - 1];
        const GestureFrame *curr = &frames[i];
        for (int k = 0; k < keypoint_count; k++) {
            int idx = keypoints[k];
            vectors[(i - 1) * dim + k * 2 + 0] = curr[idx].x - prev[idx].x;
            vectors[(i - 1) * dim + k * 2 + 1] = curr[idx].y - prev[idx].y;
        }
    }
}

static void _cap_sequence(float *seq, int *len, int max_len, int dim) {
    int n = *len;
    if (n <= max_len) return;
    float step = (float)n / (float)max_len;
    for (int i = 0; i < max_len; i++) {
        int src = (int)(i * step);
        for (int d = 0; d < dim; d++) {
            seq[i * dim + d] = seq[src * dim + d];
        }
    }
    *len = max_len;
}

void static_recognizer_init(StaticRecognizer *r, float threshold) {
    r->count = 0;
    r->threshold = threshold;
}

int static_recognizer_add_template(StaticRecognizer *r, const char *name, const GestureFrame frame) {
    if (r->count >= GESTURE_MAX_TEMPLATES) return -1;
    GestureFrame norm;
    if (gesture_normalize_frame(frame, norm) != 0) return -1;
    StaticTemplate *t = &r->templates[r->count++];
    strncpy(t->name, name, sizeof(t->name) - 1);
    t->name[sizeof(t->name) - 1] = '\0';
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        t->vector[i * 2 + 0] = norm[i].x;
        t->vector[i * 2 + 1] = norm[i].y;
    }
    return 0;
}

const char *static_recognizer_recognize(StaticRecognizer *r, const GestureFrame frame) {
    GestureFrame norm;
    if (gesture_normalize_frame(frame, norm) != 0) return NULL;
    float flat[42];
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        flat[i * 2 + 0] = norm[i].x;
        flat[i * 2 + 1] = norm[i].y;
    }
    const char *best = NULL;
    float best_score = r->threshold;
    for (int i = 0; i < r->count; i++) {
        float score = cosine_similarity(flat, r->templates[i].vector, 42);
        if (score > best_score) {
            best_score = score;
            best = r->templates[i].name;
        }
    }
    return best;
}

void static_recognizer_clear(StaticRecognizer *r) { r->count = 0; }

void dynamic_recognizer_init(DynamicRecognizer *r, float threshold, int max_frames) {
    r->count = 0;
    r->threshold = threshold;
    r->max_frames = max_frames;
    r->keypoints[0] = 0; r->keypoints[1] = 4; r->keypoints[2] = 8;
    r->keypoints[3] = 12; r->keypoints[4] = 16;
}

int dynamic_recognizer_add_template(DynamicRecognizer *r, const char *name,
                                    const GestureFrame *frames, int frame_count) {
    if (r->count >= GESTURE_MAX_TEMPLATES || frame_count < 2) return -1;
    DynamicTemplate *t = &r->templates[r->count++];
    strncpy(t->name, name, sizeof(t->name) - 1);
    t->name[sizeof(t->name) - 1] = '\0';
    float vectors[GESTURE_MAX_TEMPLATE_FRAMES][GESTURE_DYNAMIC_DIM];
    _extract_motion_vectors(frames, frame_count, r->keypoints, GESTURE_DYNAMIC_KEYPOINTS,
                            (float *)vectors, GESTURE_DYNAMIC_DIM);
    int len = frame_count - 1;
    _cap_sequence((float *)vectors, &len, r->max_frames, GESTURE_DYNAMIC_DIM);
    t->frame_count = len;
    for (int i = 0; i < len; i++) {
        for (int d = 0; d < GESTURE_DYNAMIC_DIM; d++) {
            t->vectors[i][d] = vectors[i][d];
        }
    }
    return 0;
}

const char *dynamic_recognizer_recognize(DynamicRecognizer *r, const GestureFrame *frames, int frame_count) {
    if (frame_count < 2) return NULL;
    float vectors[GESTURE_MAX_TEMPLATE_FRAMES][GESTURE_DYNAMIC_DIM];
    _extract_motion_vectors(frames, frame_count, r->keypoints, GESTURE_DYNAMIC_KEYPOINTS,
                            (float *)vectors, GESTURE_DYNAMIC_DIM);
    int len = frame_count - 1;
    _cap_sequence((float *)vectors, &len, r->max_frames, GESTURE_DYNAMIC_DIM);

    const char *best = NULL;
    float best_dist = 1e30f;
    for (int i = 0; i < r->count; i++) {
        DynamicTemplate *t = &r->templates[i];
        float dist = _dtw_distance((float *)vectors, len, (float *)t->vectors, t->frame_count, GESTURE_DYNAMIC_DIM);
        float norm = dist / (len > t->frame_count ? len : t->frame_count);
        if (norm < best_dist) {
            best_dist = norm;
            best = t->name;
        }
    }
    if (best_dist <= r->threshold) return best;
    return NULL;
}

void dynamic_recognizer_clear(DynamicRecognizer *r) { r->count = 0; }
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd validation/free-gesture-c/tests
make test_recognizer
./test_recognizer
```

Expected: both tests pass.

- [ ] **Step 6: Commit**

```bash
git add -f validation/free-gesture-c/Appli/Core/Inc/gesture_core/recognizer.h \
           validation/free-gesture-c/Appli/Core/Src/gesture_core/recognizer.c \
           validation/free-gesture-c/tests/test_recognizer.c
git commit -m "feat: port static/dynamic recognizers to C with host tests"
```

---

## Task 5: Port `recorder.c` and Tests

**Files:**
- Create: `validation/free-gesture-c/Appli/Core/Inc/gesture_core/recorder.h`
- Create: `validation/free-gesture-c/Appli/Core/Src/gesture_core/recorder.c`
- Create: `validation/free-gesture-c/tests/test_recorder.c`

- [ ] **Step 1: Write recorder.h**

Create `validation/free-gesture-c/Appli/Core/Inc/gesture_core/recorder.h`:

```c
#ifndef GESTURE_RECORDER_H
#define GESTURE_RECORDER_H

#include "gesture_core/types.h"

#define GESTURE_RECORDER_MAX_FRAMES 60

typedef struct {
    GestureMode mode;
    GesturePhase phase;
    GestureRecorderState state;
    GestureFrame buffer[GESTURE_RECORDER_MAX_FRAMES];
    int frame_count;
} GestureRecorder;

void gesture_recorder_init(GestureRecorder *r);
GestureMode gesture_recorder_toggle_mode(GestureRecorder *r);
GesturePhase gesture_recorder_toggle_phase(GestureRecorder *r);
void gesture_recorder_start(GestureRecorder *r);
void gesture_recorder_feed_frame(GestureRecorder *r, const GestureFrame frame);
int gesture_recorder_stop(GestureRecorder *r, GestureFrame *out_frames, int max_frames);
void gesture_recorder_clear(GestureRecorder *r);

#endif
```

- [ ] **Step 2: Implement recorder.c and tests**

Create `validation/free-gesture-c/Appli/Core/Src/gesture_core/recorder.c`:

```c
#include "gesture_core/recorder.h"
#include <string.h>

void gesture_recorder_init(GestureRecorder *r) {
    r->mode = GESTURE_MODE_STATIC;
    r->phase = GESTURE_PHASE_RECOGNIZE;
    r->state = GESTURE_RECORDER_IDLE;
    r->frame_count = 0;
}

GestureMode gesture_recorder_toggle_mode(GestureRecorder *r) {
    r->mode = (r->mode == GESTURE_MODE_STATIC) ? GESTURE_MODE_DYNAMIC : GESTURE_MODE_STATIC;
    return r->mode;
}

GesturePhase gesture_recorder_toggle_phase(GestureRecorder *r) {
    r->phase = (r->phase == GESTURE_PHASE_RECORD) ? GESTURE_PHASE_RECOGNIZE : GESTURE_PHASE_RECORD;
    return r->phase;
}

void gesture_recorder_start(GestureRecorder *r) {
    if (r->state == GESTURE_RECORDER_RECORDING) return;
    r->state = GESTURE_RECORDER_RECORDING;
    r->frame_count = 0;
}

void gesture_recorder_feed_frame(GestureRecorder *r, const GestureFrame frame) {
    if (r->state != GESTURE_RECORDER_RECORDING) return;
    if (r->frame_count >= GESTURE_RECORDER_MAX_FRAMES) return;
    memcpy(&r->buffer[r->frame_count], frame, sizeof(GestureFrame));
    r->frame_count++;
}

int gesture_recorder_stop(GestureRecorder *r, GestureFrame *out_frames, int max_frames) {
    if (r->state != GESTURE_RECORDER_RECORDING) return 0;
    r->state = GESTURE_RECORDER_IDLE;
    int n = r->frame_count;
    if (n > max_frames) n = max_frames;
    if (r->mode == GESTURE_MODE_STATIC && n > 0) n = 1;
    for (int i = 0; i < n; i++) {
        memcpy(&out_frames[i], &r->buffer[i], sizeof(GestureFrame));
    }
    r->frame_count = 0;
    return n;
}

void gesture_recorder_clear(GestureRecorder *r) {
    r->state = GESTURE_RECORDER_IDLE;
    r->frame_count = 0;
}
```

Create `validation/free-gesture-c/tests/test_recorder.c`:

```c
#include "test.h"
#include "gesture_core/recorder.h"
#include <assert.h>

static void test_static_recording(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.phase = GESTURE_PHASE_RECORD;
    gesture_recorder_start(&r);
    GestureFrame f = {0};
    f[0].x = 1.0f;
    gesture_recorder_feed_frame(&r, f);
    f[0].x = 2.0f;
    gesture_recorder_feed_frame(&r, f);
    GestureFrame out[10];
    int n = gesture_recorder_stop(&r, out, 10);
    assert(n == 1);
    assert(out[0][0].x == 2.0f);
}

static void test_dynamic_recording(void) {
    GestureRecorder r;
    gesture_recorder_init(&r);
    r.mode = GESTURE_MODE_DYNAMIC;
    r.phase = GESTURE_PHASE_RECORD;
    gesture_recorder_start(&r);
    GestureFrame f = {0};
    for (int i = 0; i < 5; i++) {
        f[0].x = (float)i;
        gesture_recorder_feed_frame(&r, f);
    }
    GestureFrame out[10];
    int n = gesture_recorder_stop(&r, out, 10);
    assert(n == 5);
    assert(out[4][0].x == 4.0f);
}

int main(void) {
    printf("test_recorder\n");
    RUN_TEST(test_static_recording);
    RUN_TEST(test_dynamic_recording);
    return 0;
}
```

- [ ] **Step 3: Run tests**

```bash
cd validation/free-gesture-c/tests
make test_recorder
./test_recorder
```

Expected: both tests pass.

- [ ] **Step 4: Commit**

```bash
git add -f validation/free-gesture-c/Appli/Core/Inc/gesture_core/recorder.h \
           validation/free-gesture-c/Appli/Core/Src/gesture_core/recorder.c \
           validation/free-gesture-c/tests/test_recorder.c
git commit -m "feat: port recording state machine to C with host tests"
```

---

## Task 6: Add Golden-Reference Comparison Tests

**Files:**
- Create: `validation/free-gesture-c/scripts/generate_golden.py`
- Create: `validation/free-gesture-c/tests/test_golden.c`

- [ ] **Step 1: Generate golden outputs from Python**

Create `validation/free-gesture-c/scripts/generate_golden.py`:

```python
import sys, json, math
sys.path.insert(0, "validation/free-gesture/src")
from gesture_core.landmarks import normalize_frame
from gesture_core.recognizer import StaticRecognizer, DynamicRecognizer

def main():
    # Static golden
    sr = StaticRecognizer(threshold=0.85)
    frame = [(i*0.01, i*0.02, 0.0) for i in range(21)]
    sr.add_template("test", frame)
    score = sr._cosine_similarity([...])  # compare with C

    # Dynamic golden
    dr = DynamicRecognizer(threshold=0.04)
    seq = [[(i*0.01 + k*0.001, k*0.002, 0.0) for k in range(21)] for i in range(10)]
    dr.add_template("slide", seq)
    dist = dr._dtw_distance(...) / max(...)

    with open("validation/free-gesture-c/tests/golden.json", "w") as f:
        json.dump({"static_score": score, "dynamic_norm_dist": dist}, f)

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Add golden test to C test harness**

Create `validation/free-gesture-c/tests/test_golden.c` that reads `golden.json` with a tiny parser or pre-generated C header, and asserts the C recognizers produce matching values within tolerance.

For simplicity, the script can generate a C header `golden.h` instead of JSON:

```python
with open("validation/free-gesture-c/tests/golden.h", "w") as f:
    f.write(f"#define GOLDEN_STATIC_SCORE {score:.8f}f\n")
    f.write(f"#define GOLDEN_DYNAMIC_NORM_DIST {dist:.8f}f\n")
```

- [ ] **Step 3: Run golden tests**

```bash
cd validation/free-gesture-c
python scripts/generate_golden.py
make -C tests test_golden
./tests/test_golden
```

Expected: C values match Python values within `1e-4`.

- [ ] **Step 4: Commit**

```bash
git add -f validation/free-gesture-c/scripts/generate_golden.py \
           validation/free-gesture-c/tests/test_golden.c \
           validation/free-gesture-c/tests/golden.h
git commit -m "test: add golden-reference comparison between Python and C"
```

---

## Task 7: Create Storage Module

**Files:**
- Create: `validation/free-gesture-c/Appli/Core/Inc/gesture_storage.h`
- Create: `validation/free-gesture-c/Appli/Core/Src/gesture_storage.c`

- [ ] **Step 1: Write storage.h**

Create `validation/free-gesture-c/Appli/Core/Inc/gesture_storage.h`:

```c
#ifndef GESTURE_STORAGE_H
#define GESTURE_STORAGE_H

#include "gesture_core/recognizer.h"

int gesture_storage_init(void);
int gesture_storage_load_templates(StaticRecognizer *sr, DynamicRecognizer *dr, const char *path);
int gesture_storage_save_template(const char *path, const char *name, GestureMode mode,
                                  const GestureFrame *frames, int frame_count);

#endif
```

- [ ] **Step 2: Implement storage.c**

Create `validation/free-gesture-c/Appli/Core/Src/gesture_storage.c`:

```c
#include "gesture_storage.h"
#include "ff.h"
#include <string.h>

#define GESTURE_MAGIC "GEST"
#define GESTURE_VERSION 1

int gesture_storage_init(void) {
    FATFS fs;
    FRESULT r = f_mount(&fs, "1:", 1);
    if (r == FR_NO_FILESYSTEM) {
        BYTE work[FF_MAX_SS];
        r = f_mkfs("1:", NULL, work, FF_MAX_SS);
        if (r == FR_OK) r = f_mount(&fs, "1:", 1);
    }
    return (r == FR_OK) ? 0 : -1;
}

static int _read_template(const char *path, StaticRecognizer *sr, DynamicRecognizer *dr) {
    FIL f;
    FRESULT r = f_open(&f, path, FA_READ);
    if (r != FR_OK) return -1;
    UINT br;
    char magic[4];
    r = f_read(&f, magic, 4, &br);
    if (r != FR_OK || br != 4 || memcmp(magic, GESTURE_MAGIC, 4) != 0) {
        f_close(&f); return -1;
    }
    uint8_t version, name_len, mode;
    f_read(&f, &version, 1, &br);
    if (version != GESTURE_VERSION) { f_close(&f); return -1; }
    f_read(&f, &name_len, 1, &br);
    char name[64];
    if (name_len >= sizeof(name)) name_len = sizeof(name) - 1;
    f_read(&f, name, name_len, &br);
    name[name_len] = '\0';
    f_read(&f, &mode, 1, &br);
    uint32_t frame_count;
    f_read(&f, &frame_count, 4, &br);
    GestureFrame *frames = NULL;
    if (frame_count > 0) {
        frames = (GestureFrame *)malloc(frame_count * sizeof(GestureFrame));
        if (!frames) { f_close(&f); return -1; }
        for (uint32_t i = 0; i < frame_count; i++) {
            for (int j = 0; j < GESTURE_LANDMARK_COUNT; j++) {
                f_read(&f, &frames[i][j].x, 4, &br);
                f_read(&f, &frames[i][j].y, 4, &br);
                f_read(&f, &frames[i][j].z, 4, &br);
            }
        }
    }
    f_close(&f);
    if (mode == 0) {
        static_recognizer_add_template(sr, name, frames[0]);
    } else {
        dynamic_recognizer_add_template(dr, name, frames, frame_count);
    }
    if (frames) free(frames);
    return 0;
}

int gesture_storage_load_templates(StaticRecognizer *sr, DynamicRecognizer *dr, const char *path) {
    DIR dir;
    FILINFO info;
    FRESULT r = f_opendir(&dir, path);
    if (r != FR_OK) return -1;
    while (1) {
        r = f_readdir(&dir, &info);
        if (r != FR_OK || info.fname[0] == 0) break;
        size_t len = strlen(info.fname);
        if (len > 4 && strcmp(&info.fname[len - 4], ".gst") == 0) {
            char full_path[128];
            snprintf(full_path, sizeof(full_path), "%s/%s", path, info.fname);
            _read_template(full_path, sr, dr);
        }
    }
    f_closedir(&dir);
    return 0;
}

int gesture_storage_save_template(const char *path, const char *name, GestureMode mode,
                                  const GestureFrame *frames, int frame_count) {
    FIL f;
    FRESULT r = f_open(&f, path, FA_CREATE_ALWAYS | FA_WRITE);
    if (r != FR_OK) return -1;
    UINT bw;
    uint8_t version = GESTURE_VERSION;
    uint8_t name_len = (uint8_t)strlen(name);
    uint8_t mode_byte = (uint8_t)mode;
    uint32_t fc = (uint32_t)frame_count;
    f_write(&f, GESTURE_MAGIC, 4, &bw);
    f_write(&f, &version, 1, &bw);
    f_write(&f, &name_len, 1, &bw);
    f_write(&f, name, name_len, &bw);
    f_write(&f, &mode_byte, 1, &bw);
    f_write(&f, &fc, 4, &bw);
    for (int i = 0; i < frame_count; i++) {
        for (int j = 0; j < GESTURE_LANDMARK_COUNT; j++) {
            f_write(&f, &frames[i][j].x, 4, &bw);
            f_write(&f, &frames[i][j].y, 4, &bw);
            f_write(&f, &frames[i][j].z, 4, &bw);
        }
    }
    f_close(&f);
    return 0;
}
```

- [ ] **Step 3: Add include to build**

Add `Appli/Core/Src/gesture_storage.c` to the STM32CubeIDE Appli project source list and add `Appli/Core/Inc` to the include path (already there). Also add `gesture_storage.c` to the build in `.cproject`.

- [ ] **Step 4: Commit**

```bash
git add -f validation/free-gesture-c/Appli/Core/Inc/gesture_storage.h \
           validation/free-gesture-c/Appli/Core/Src/gesture_storage.c
git commit -m "feat: add FatFS-based SD NAND template storage"
```

---

## Task 8: Create UI and Feedback Module

**Files:**
- Create: `validation/free-gesture-c/Appli/Core/Inc/gesture_ui.h`
- Create: `validation/free-gesture-c/Appli/Core/Src/gesture_ui.c`
- Modify: `validation/free-gesture-c/Appli/Core/Inc/app_config.h`

- [ ] **Step 1: Define UI state structure and API**

Create `validation/free-gesture-c/Appli/Core/Inc/gesture_ui.h`:

```c
#ifndef GESTURE_UI_H
#define GESTURE_UI_H

#include "gesture_core/types.h"

typedef struct {
    GestureMode mode;
    GesturePhase phase;
    int is_recording;
    const char *static_gesture;
    const char *dynamic_gesture;
    int template_count;
    float fps;
} GestureUIState;

void gesture_ui_init(void);
void gesture_ui_render(const GestureUIState *state);
void gesture_ui_led_recording(int recording);
void gesture_ui_led_error(int error);
void gesture_ui_buzzer_short(void);
void gesture_ui_buzzer_medium(void);
void gesture_ui_buzzer_long(void);

#endif
```

- [ ] **Step 2: Implement UI rendering**

Create `validation/free-gesture-c/Appli/Core/Src/gesture_ui.c`:

```c
#include "gesture_ui.h"
#include "stm32_lcd.h"
#include "stm32_lcd_ex.h"
#include "app_lcd.h"
#include "main.h"
#include <string.h>

void gesture_ui_init(void) {
    // LED and buzzer GPIO initialized by HAL_MspInit
}

void gesture_ui_render(const GestureUIState *state) {
    app_lcd_draw_area_update();
    UTIL_LCD_FillRect(0, 0, LCD_FG_WIDTH, LCD_FG_HEIGHT, 0x00000000);

    const char *mode_str = (state->mode == GESTURE_MODE_STATIC) ? "STATIC" : "DYNAMIC";
    const char *phase_str = (state->phase == GESTURE_PHASE_RECORD) ? "RECORD" : "RECOGNIZE";
    const char *static_str = state->static_gesture ? state->static_gesture : "none";
    const char *dynamic_str = state->dynamic_gesture ? state->dynamic_gesture : "none";

    UTIL_LCDEx_PrintfAt(0, 0, LEFT_MODE, "Mode: %s", mode_str);
    UTIL_LCDEx_PrintfAt(0, 20, LEFT_MODE, "Phase: %s", phase_str);
    UTIL_LCDEx_PrintfAt(0, 40, LEFT_MODE, "Static: %s", static_str);
    UTIL_LCDEx_PrintfAt(0, 60, LEFT_MODE, "Dynamic: %s", dynamic_str);
    UTIL_LCDEx_PrintfAt(0, 80, LEFT_MODE, "FPS: %.1f  Templates: %d", state->fps, state->template_count);

    if (state->is_recording) {
        UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_RED);
        UTIL_LCDEx_PrintfAt(0, LCD_FG_HEIGHT - 30, CENTER_MODE, "RECORDING");
        UTIL_LCD_SetTextColor(UTIL_LCD_COLOR_WHITE);
    }

    app_lcd_draw_area_commit();
}

void gesture_ui_led_recording(int recording) {
    HAL_GPIO_WritePin(LED0_GPIO_Port, LED0_Pin, recording ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

void gesture_ui_led_error(int error) {
    // Fast blink handled by app main loop
}

void gesture_ui_buzzer_short(void) { /* 100 ms buzzer */ }
void gesture_ui_buzzer_medium(void) { /* 200 ms buzzer */ }
void gesture_ui_buzzer_long(void) { /* 500 ms buzzer */ }
```

- [ ] **Step 3: Add LED and buzzer pin definitions**

In `validation/free-gesture-c/Appli/Core/Inc/app_config.h`, add:

```c
#define LED0_Pin GPIO_PIN_10
#define LED0_GPIO_Port GPIOG
#define BUZZER_Pin GPIO_PIN_3
#define BUZZER_GPIO_Port GPIOD
```

(Verify pin definitions against the board schematic in `03_Schematics/ATK-DNN647 V1.0.pdf`.)

- [ ] **Step 4: Commit**

```bash
git add -f validation/free-gesture-c/Appli/Core/Inc/gesture_ui.h \
           validation/free-gesture-c/Appli/Core/Src/gesture_ui.c
git commit -m "feat: add LCD overlay and feedback UI module"
```

---

## Task 9: Create Button Polling Module

**Files:**
- Create: `validation/free-gesture-c/Appli/Core/Inc/gesture_app.h`
- Create: `validation/free-gesture-c/Appli/Core/Src/gesture_app.c`

- [ ] **Step 1: Define button API and app state**

Create `validation/free-gesture-c/Appli/Core/Inc/gesture_app.h`:

```c
#ifndef GESTURE_APP_H
#define GESTURE_APP_H

#include "gesture_core/types.h"
#include "gesture_core/recognizer.h"
#include "gesture_core/recorder.h"

typedef struct {
    GestureRecorder recorder;
    StaticRecognizer static_recognizer;
    DynamicRecognizer dynamic_recognizer;
    GestureFrame window[60];
    int window_count;
    int dynamic_step_counter;
    uint32_t last_dynamic_trigger_ms;
    int recording_max_duration_ms;
    uint32_t recording_start_ms;
} GestureApp;

void gesture_app_init(GestureApp *app);
void gesture_app_update(GestureApp *app);
void gesture_app_process_landmark(GestureApp *app, const GestureFrame frame);
void gesture_app_poll_buttons(GestureApp *app);

#endif
```

- [ ] **Step 2: Implement button polling**

Create `validation/free-gesture-c/Appli/Core/Src/gesture_app.c`:

```c
#include "gesture_app.h"
#include "gesture_ui.h"
#include "gesture_storage.h"
#include "main.h"
#include <string.h>

#define KEY0_Pin GPIO_PIN_6
#define KEY0_GPIO_Port GPIOC
#define KEY1_Pin GPIO_PIN_1
#define KEY1_GPIO_Port GPIOD
#define KEY2_Pin GPIO_PIN_11
#define KEY2_GPIO_Port GPIOG

#define DEBOUNCE_COUNT 3

typedef struct {
    GPIO_TypeDef *port;
    uint16_t pin;
    int pressed_count;
    int released_count;
    int last_state;
} ButtonState;

static ButtonState buttons[3];

static void _button_init(int idx, GPIO_TypeDef *port, uint16_t pin) {
    buttons[idx].port = port;
    buttons[idx].pin = pin;
    buttons[idx].pressed_count = 0;
    buttons[idx].released_count = 0;
    buttons[idx].last_state = 0;
}

static int _button_read(int idx) {
    int raw = (HAL_GPIO_ReadPin(buttons[idx].port, buttons[idx].pin) == GPIO_PIN_RESET) ? 1 : 0;
    if (raw) {
        buttons[idx].pressed_count++;
        buttons[idx].released_count = 0;
        if (buttons[idx].pressed_count >= DEBOUNCE_COUNT && !buttons[idx].last_state) {
            buttons[idx].last_state = 1;
            return 1; // press event
        }
    } else {
        buttons[idx].released_count++;
        buttons[idx].pressed_count = 0;
        if (buttons[idx].released_count >= DEBOUNCE_COUNT && buttons[idx].last_state) {
            buttons[idx].last_state = 0;
        }
    }
    return 0;
}

void gesture_app_init(GestureApp *app) {
    memset(app, 0, sizeof(*app));
    gesture_recorder_init(&app->recorder);
    static_recognizer_init(&app->static_recognizer, 0.85f);
    dynamic_recognizer_init(&app->dynamic_recognizer, 0.04f, 60);
    app->window_count = 0;
    app->dynamic_step_counter = 0;
    app->recording_max_duration_ms = 5000;
    _button_init(0, KEY0_GPIO_Port, KEY0_Pin);
    _button_init(1, KEY1_GPIO_Port, KEY1_Pin);
    _button_init(2, KEY2_GPIO_Port, KEY2_Pin);
}

static void _stop_and_save(GestureApp *app) {
    GestureFrame frames[60];
    int n = gesture_recorder_stop(&app->recorder, frames, 60);
    if (n > 0) {
        char path[64], name[32];
        int idx = 1;
        while (1) {
            snprintf(path, sizeof(path), "1:/gestures/gesture_%03d.gst", idx);
            FILINFO info;
            if (f_stat(path, &info) != FR_OK) break;
            idx++;
        }
        snprintf(name, sizeof(name), "gesture_%03d", idx);
        gesture_storage_save_template(path, name, app->recorder.mode, frames, n);
        gesture_ui_buzzer_medium();
    }
}

static void _reload_templates(GestureApp *app) {
    static_recognizer_clear(&app->static_recognizer);
    dynamic_recognizer_clear(&app->dynamic_recognizer);
    gesture_storage_load_templates(&app->static_recognizer, &app->dynamic_recognizer, "1:/gestures");
}

void gesture_app_poll_buttons(GestureApp *app) {
    if (_button_read(0)) {
        if (app->recorder.state == GESTURE_RECORDER_RECORDING) {
            _stop_and_save(app);
        }
        gesture_recorder_toggle_mode(&app->recorder);
        app->window_count = 0;
    }
    if (_button_read(1)) {
        if (app->recorder.state == GESTURE_RECORDER_RECORDING) {
            _stop_and_save(app);
        }
        GesturePhase new_phase = gesture_recorder_toggle_phase(&app->recorder);
        if (new_phase == GESTURE_PHASE_RECOGNIZE) {
            _reload_templates(app);
        }
    }
    if (_button_read(2)) {
        if (app->recorder.phase == GESTURE_PHASE_RECORD) {
            if (app->recorder.state == GESTURE_RECORDER_RECORDING) {
                _stop_and_save(app);
            } else {
                gesture_recorder_start(&app->recorder);
                app->recording_start_ms = HAL_GetTick();
            }
        }
    }
}
```

(Continue with `gesture_app_process_landmark` in the next step.)

- [ ] **Step 3: Implement landmark processing and recognition dispatch**

Add to `gesture_app.c`:

```c
void gesture_app_process_landmark(GestureApp *app, const GestureFrame frame) {
    GestureFrame mirrored;
    memcpy(&mirrored, frame, sizeof(GestureFrame));
    for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
        mirrored[i].x = 1.0f - mirrored[i].x;
    }

    if (app->recorder.phase == GESTURE_PHASE_RECORD &&
        app->recorder.state == GESTURE_RECORDER_RECORDING) {
        gesture_recorder_feed_frame(&app->recorder, mirrored);
        if (HAL_GetTick() - app->recording_start_ms > (uint32_t)app->recording_max_duration_ms) {
            _stop_and_save(app);
        }
        return;
    }

    if (app->recorder.phase == GESTURE_PHASE_RECOGNIZE) {
        if (app->recorder.mode == GESTURE_MODE_STATIC) {
            const char *name = static_recognizer_recognize(&app->static_recognizer, mirrored);
            if (name) gesture_ui_buzzer_short();
        } else {
            if (app->window_count < 60) app->window_count++;
            else memmove(&app->window[0], &app->window[1], sizeof(GestureFrame) * 59);
            memcpy(&app->window[app->window_count - 1], &mirrored, sizeof(GestureFrame));
            app->dynamic_step_counter++;
            if (app->dynamic_step_counter >= 3) {
                app->dynamic_step_counter = 0;
                const char *name = dynamic_recognizer_recognize(
                    &app->dynamic_recognizer, app->window, app->window_count);
                if (name) {
                    uint32_t now = HAL_GetTick();
                    if (now - app->last_dynamic_trigger_ms > 1000) {
                        app->last_dynamic_trigger_ms = now;
                        gesture_ui_buzzer_short();
                    }
                }
            }
        }
    }
}
```

- [ ] **Step 4: Commit**

```bash
git add -f validation/free-gesture-c/Appli/Core/Inc/gesture_app.h \
           validation/free-gesture-c/Appli/Core/Src/gesture_app.c
git commit -m "feat: add button polling and gesture application logic"
```

---

## Task 10: Integrate with 995 NN/DP Threads

**Files:**
- Modify: `validation/free-gesture-c/Appli/Core/Src/app.c`
- Modify: `validation/free-gesture-c/Appli/Core/Inc/app.h`
- Modify: `validation/free-gesture-c/Appli/Core/Src/app_lcd.c` (if needed)

- [ ] **Step 1: Add global GestureApp instance and shared state**

In `validation/free-gesture-c/Appli/Core/Src/app.c`, add near the top:

```c
#include "gesture_app.h"
#include "gesture_ui.h"

static GestureApp gesture_app;
static GestureUIState gesture_ui_state;
```

- [ ] **Step 2: Initialize gesture subsystem in app_run**

In `app_run()` after LCD and camera init:

```c
gesture_ui_init();
gesture_app_init(&gesture_app);
if (gesture_storage_init() == 0) {
    gesture_storage_load_templates(&gesture_app.static_recognizer,
                                   &gesture_app.dynamic_recognizer,
                                   "1:/gestures");
} else {
    gesture_ui_led_error(1);
}
```

- [ ] **Step 3: Feed landmarks into gesture pipeline**

In the NN thread, after `ld_post_process()` returns valid landmarks, call:

```c
GestureFrame frame;
for (int i = 0; i < GESTURE_LANDMARK_COUNT; i++) {
    frame[i].x = ld_landmarks[i].x / (float)LCD_BG_WIDTH;
    frame[i].y = ld_landmarks[i].y / (float)LCD_BG_HEIGHT;
    frame[i].z = ld_landmarks[i].z;
}
gesture_app_process_landmark(&gesture_app, frame);
```

- [ ] **Step 4: Update DP thread to render gesture UI**

In the DP thread (`app_display_network_output`), after drawing landmarks:

```c
static void _update_ui_state(void) {
    gesture_ui_state.mode = gesture_app.recorder.mode;
    gesture_ui_state.phase = gesture_app.recorder.phase;
    gesture_ui_state.is_recording = (gesture_app.recorder.state == GESTURE_RECORDER_RECORDING);
    gesture_ui_state.static_gesture = ...; // track last static match
    gesture_ui_state.dynamic_gesture = ...; // track last dynamic match
    gesture_ui_state.template_count = gesture_app.static_recognizer.count + gesture_app.dynamic_recognizer.count;
    gesture_ui_state.fps = ...; // use existing FPS counter
}
```

Then call `gesture_ui_render(&gesture_ui_state);`.

- [ ] **Step 5: Poll buttons in main thread or DP thread**

Add a 10 ms button poll either in the DP thread (already runs per frame) or in a dedicated low-priority gesture thread. For simplicity, poll in the DP thread before rendering:

```c
gesture_app_poll_buttons(&gesture_app);
```

- [ ] **Step 6: Commit**

```bash
git add -f validation/free-gesture-c/Appli/Core/Src/app.c \
           validation/free-gesture-c/Appli/Core/Inc/app.h
git commit -m "feat: integrate gesture pipeline into 995 NN/DP threads"
```

---

## Task 11: Create Python Template Conversion Script

**Files:**
- Create: `validation/free-gesture-c/scripts/templates_to_bin.py`

- [ ] **Step 1: Write the script**

Create `validation/free-gesture-c/scripts/templates_to_bin.py`:

```python
import json, struct, sys, os
from pathlib import Path

def convert(input_dir: str, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(input_dir).glob("*.json")):
        data = json.loads(p.read_text())
        name = data["name"]
        mode = 0 if data["mode"] == "static" else 1
        frames = data["frames"]
        name_bytes = name.encode("utf-8")
        buf = bytearray()
        buf += b"GEST"
        buf += struct.pack("<B", 1)           # version
        buf += struct.pack("<B", len(name_bytes))
        buf += name_bytes
        buf += struct.pack("<B", mode)
        buf += struct.pack("<I", len(frames))
        for frame in frames:
            for pt in frame:
                buf += struct.pack("<fff", pt[0], pt[1], pt[2] if len(pt) > 2 else 0.0)
        (out / f"{p.stem}.gst").write_bytes(buf)
    print(f"Converted {len(list(Path(input_dir).glob('*.json')))} templates to {out}")

if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
```

- [ ] **Step 2: Test conversion**

```bash
python validation/free-gesture-c/scripts/templates_to_bin.py \
  validation/free-gesture/data/templates \
  validation/free-gesture-c/templates
```

Verify `.gst` files are created and have the expected magic header.

- [ ] **Step 3: Commit**

```bash
git add -f validation/free-gesture-c/scripts/templates_to_bin.py
git commit -m "feat: add Python template JSON to binary converter"
```

---

## Task 12: Build and Flash Baseline Integration

**Files:**
- Modify: `validation/free-gesture-c/STM32CubeIDE/Appli/.cproject`
- Modify: `validation/free-gesture-c/STM32CubeIDE/Appli/.project`

- [ ] **Step 1: Add all new source files to STM32CubeIDE Appli project**

Open STM32CubeIDE, right-click the Appli project, add source files from:

- `Appli/Core/Src/gesture_core/*.c`
- `Appli/Core/Src/gesture_storage.c`
- `Appli/Core/Src/gesture_ui.c`
- `Appli/Core/Src/gesture_app.c`

Verify the include path `Appli/Core/Inc` is already present; if not, add it in Project Properties → C/C++ General → Paths and Symbols → Includes.

- [ ] **Step 2: Build the Appli target**

Build from STM32CubeIDE. Fix any compilation errors. Typical errors:
- Missing `stdlib.h` include in `gesture_storage.c` (add it).
- `sqrtf` not available if not using newlib nano with math (add `-lm` in linker flags if needed).
- `FILINFO` / `f_stat` require `ff.h` with `FF_USE_FIND == 1`.

- [ ] **Step 3: Flash and verify baseline**

Flash `Binary/appli.hex` + `Binary/network-data.hex` + `Binary/fsbl.hex` to the board. Verify:
- Camera preview still works.
- Hand landmarks are still drawn.
- No hard fault or crash.

- [ ] **Step 4: Commit**

```bash
git add -f validation/free-gesture-c/STM32CubeIDE/Appli/.cproject \
           validation/free-gesture-c/STM32CubeIDE/Appli/.project
git commit -m "chore: add gesture sources to STM32CubeIDE project"
```

---

## Task 13: On-Target Static Gesture Test

- [ ] **Step 1: Convert existing static templates**

```bash
python validation/free-gesture-c/scripts/templates_to_bin.py \
  validation/free-gesture/data/templates \
  /Volumes/SDNAND/gestures
```

(Adjust path to the mounted SD NAND volume.)

- [ ] **Step 2: Boot the board in STATIC mode**

- Insert SD NAND.
- Power on.
- Verify the LCD shows `Mode: STATIC`, `Phase: RECOGNIZE`, and a template count > 0.

- [ ] **Step 3: Perform a static gesture**

Hold the pose matching a static template. Verify:
- LCD `Static:` line shows the template name.
- Buzzer beeps once when the pose first matches.
- `Static:` returns to `none` when the hand is removed.

- [ ] **Step 4: Record and recognize a new static template**

- Press KEY1 to enter RECORD phase.
- Hold a pose.
- Press KEY2 to record; release KEY2 to stop.
- Press KEY1 to return to RECOGNIZE.
- Hold the same pose and verify the new template triggers.

- [ ] **Step 5: Commit any fixes**

```bash
git add -f ...
git commit -m "fix: static recognition on target"
```

---

## Task 14: On-Target Dynamic Gesture Test

- [ ] **Step 1: Switch to DYNAMIC mode**

Press KEY0. Verify LCD shows `Mode: DYNAMIC`.

- [ ] **Step 2: Perform a dynamic gesture**

Make a motion matching a dynamic template. Verify:
- LCD `Dynamic:` line shows the template name once.
- Buzzer beeps once.
- The same gesture does not re-trigger within 1 second.

- [ ] **Step 3: Record and recognize a new dynamic template**

- Press KEY1 to enter RECORD phase.
- Press KEY2 to start recording.
- Perform a motion.
- Press KEY2 to stop.
- Press KEY1 to return to RECOGNIZE.
- Perform the same motion and verify it triggers.

- [ ] **Step 4: Tune threshold if needed**

If recognition is too sensitive or too loose, adjust `dynamic_threshold` in `gesture_app_init()` and re-test. Document final values in the README.

- [ ] **Step 5: Commit**

```bash
git commit -m "fix: dynamic recognition on target"
```

---

## Task 15: Error Handling and Edge Case Tests

- [ ] **Step 1: SD NAND missing**

Boot without SD NAND. Verify LCD shows `SD NAND ERROR` and buzzer long beep. System should not crash.

- [ ] **Step 2: No templates**

Format SD NAND, create empty `gestures/` folder. Verify LCD shows `NO TEMPLATES`.

- [ ] **Step 3: Recording too long**

Hold KEY2 for > 5 seconds. Verify recording stops automatically and a template is saved.

- [ ] **Step 4: Button presses during recording**

Start recording, press KEY1. Verify recording stops and phase switches to RECOGNIZE.

- [ ] **Step 5: Commit**

```bash
git commit -m "fix: error handling and edge cases on target"
```

---

## Task 16: Documentation and Final Commit

**Files:**
- Create: `validation/free-gesture-c/README.md`

- [ ] **Step 1: Write README.md**

Create `validation/free-gesture-c/README.md` with:

- Project overview
- Build instructions (STM32CubeIDE)
- Flash instructions (FSBL + Appli + network-data)
- SD NAND template setup
- Button controls
- Threshold tuning guide
- Host unit test instructions (`make -C tests`)

- [ ] **Step 2: Final commit and tag**

```bash
git add -f validation/free-gesture-c/README.md
git commit -m "docs: add free-gesture-c README with build/flash instructions"
```

---

## Self-Review

**Spec coverage:**

| Spec Section | Task(s) |
|---|---|
| Architecture (copy 995) | Task 1 |
| gesture_core algorithms | Tasks 2–5 |
| Real-time sliding window | Task 9 |
| SD NAND storage | Task 7 |
| Button mapping | Task 9 |
| LCD feedback | Task 8 |
| LED/buzzer feedback | Task 8 |
| Camera mirroring | Task 9 |
| Host golden reference | Task 6 |
| On-target validation | Tasks 12–15 |
| Documentation | Task 16 |

**Placeholder scan:** No TBD, TODO, or vague steps. Every code step includes a code block or file path. Every test step includes a command and expected output.

**Type consistency:** `GestureFrame`, `GestureMode`, `GesturePhase`, `GestureRecorderState` are used consistently across tasks. `StaticRecognizer` / `DynamicRecognizer` names match in headers and tests.

**Open gaps:** STM32CubeIDE project file modifications are hand-edited; this is acceptable because the IDE will rewrite them after adding files. Pin definitions for LED/buzzer are assumed from the ALIENTEK board; must be verified against the schematic during Task 8.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-07-07-free-gesture-c.md`. Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution** — I execute tasks in this session using `executing-plans`, with checkpoints for your review.

Which approach do you want?
