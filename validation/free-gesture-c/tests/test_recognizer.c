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

static void test_static_empty_recognizer(void) {
    StaticRecognizer r;
    static_recognizer_init(&r, 0.85f);
    GestureFrame frame = {0};
    frame[0].x = 0.0f; frame[0].y = 0.0f;
    frame[9].x = 0.1f; frame[9].y = 0.0f;
    assert(static_recognizer_recognize(&r, frame) == NULL);
}

static void test_dynamic_no_match(void) {
    DynamicRecognizer r;
    dynamic_recognizer_init(&r, 0.01f, 60);
    GestureFrame left[10] = {0};
    GestureFrame right[10] = {0};
    for (int i = 0; i < 10; i++) {
        left[i][0].x = -(float)i * 0.01f;
        right[i][0].x = (float)i * 0.01f;
    }
    assert(dynamic_recognizer_add_template(&r, "left", left, 10) == 0);
    assert(dynamic_recognizer_recognize(&r, right, 10) == NULL);
}

static void test_dynamic_empty_recognizer(void) {
    DynamicRecognizer r;
    dynamic_recognizer_init(&r, 0.04f, 60);
    GestureFrame seq[10] = {0};
    assert(dynamic_recognizer_recognize(&r, seq, 10) == NULL);
}

/* ------------------------------------------------------------------ */
/*  Too many templates — static side                                   */
/* ------------------------------------------------------------------ */
static void test_static_too_many_templates(void) {
    StaticRecognizer r;
    static_recognizer_init(&r, 0.85f);
    /* Valid frame for each template */
    GestureFrame f = {0};
    f[0].x = 0.0f; f[0].y = 0.0f;
    f[9].x = 0.1f; f[9].y = 0.0f;
    /* Add GESTURE_MAX_TEMPLATES = 20 templates; all should succeed */
    for (int i = 0; i < GESTURE_MAX_TEMPLATES; i++) {
        assert(static_recognizer_add_template(&r, "t", f) == 0);
    }
    /* 21st should fail */
    assert(static_recognizer_add_template(&r, "overflow", f) == -1);
    assert(r.count == GESTURE_MAX_TEMPLATES);
}

/* ------------------------------------------------------------------ */
/*  Too many templates — dynamic side                                   */
/* ------------------------------------------------------------------ */
static void test_dynamic_too_many_templates(void) {
    DynamicRecognizer r;
    dynamic_recognizer_init(&r, 0.04f, 60);
    GestureFrame seq[10] = {0};
    for (int i = 0; i < 10; i++) {
        seq[i][0].x = (float)i * 0.01f;
        seq[i][4].x = (float)i * 0.01f + 0.05f;
    }
    for (int i = 0; i < GESTURE_MAX_TEMPLATES; i++) {
        assert(dynamic_recognizer_add_template(&r, "d", seq, 10) == 0);
    }
    assert(dynamic_recognizer_add_template(&r, "overflow", seq, 10) == -1);
    assert(r.count == GESTURE_MAX_TEMPLATES);
}

/* ------------------------------------------------------------------ */
/*  Zero-frame dynamic query                                           */
/* ------------------------------------------------------------------ */
static void test_dynamic_zero_frame_query(void) {
    DynamicRecognizer r;
    dynamic_recognizer_init(&r, 0.04f, 60);
    GestureFrame seq[10] = {0};
    assert(dynamic_recognizer_add_template(&r, "t", seq, 10) == 0);
    assert(dynamic_recognizer_recognize(&r, seq, 0) == NULL);
}

/* ------------------------------------------------------------------ */
/*  Single-frame dynamic query (need at least 2 for motion vectors)    */
/* ------------------------------------------------------------------ */
static void test_dynamic_single_frame_query(void) {
    DynamicRecognizer r;
    dynamic_recognizer_init(&r, 0.04f, 60);
    GestureFrame seq[10] = {0};
    seq[0][0].x = 0.1f; seq[0][4].x = 0.2f;
    assert(dynamic_recognizer_add_template(&r, "t", seq, 10) == 0);
    /* 1 frame → < 2, returns NULL */
    assert(dynamic_recognizer_recognize(&r, seq, 1) == NULL);
}

/* ------------------------------------------------------------------ */
/*  Negative threshold — static                                         */
/*  Cosine similarity ∈ [-1, 1]; any reasonable normalized frame has   */
/*  positive similarity with itself, so a negative threshold always    */
/*  matches.                                                           */
/* ------------------------------------------------------------------ */
static void test_static_negative_threshold(void) {
    StaticRecognizer r;
    static_recognizer_init(&r, -0.5f);
    GestureFrame frame = {0};
    frame[0].x = 0.0f; frame[0].y = 0.0f;
    frame[9].x = 0.1f; frame[9].y = 0.0f;
    frame[8].x = 0.2f; frame[8].y = 0.05f;
    assert(static_recognizer_add_template(&r, "point", frame) == 0);
    /* Even a very different query should match because cosine > -0.5 */
    GestureFrame different = {0};
    different[0].x = 1.0f;    different[0].y = 2.0f;
    different[9].x = 1.3f;    different[9].y = 2.0f;
    different[8].x = 0.9f;    different[8].y = 2.2f;
    const char *name = static_recognizer_recognize(&r, different);
    assert(name != NULL && strcmp(name, "point") == 0);
}

/* ------------------------------------------------------------------ */
/*  Negative threshold — dynamic                                        */
/*  DTW distance ≥ 0, so with threshold < 0 → `best_dist <= threshold` */
/*  is always false → returns NULL.                                    */
/* ------------------------------------------------------------------ */
static void test_dynamic_negative_threshold(void) {
    DynamicRecognizer r;
    dynamic_recognizer_init(&r, -0.5f, 60);
    GestureFrame seq[10] = {0};
    for (int i = 0; i < 10; i++) {
        seq[i][0].x = (float)i * 0.01f;
        seq[i][0].y = 0.0f;
        seq[i][4].x = (float)i * 0.01f + 0.05f;
        seq[i][4].y = 0.0f;
    }
    assert(dynamic_recognizer_add_template(&r, "slide", seq, 10) == 0);
    /* Self-match fails because best_dist ≥ 0 > -0.5 threshold */
    assert(dynamic_recognizer_recognize(&r, seq, 10) == NULL);
}

/* ------------------------------------------------------------------ */
/*  Same template name twice — both stored                              */
/* ------------------------------------------------------------------ */
static void test_static_same_name_twice(void) {
    StaticRecognizer r;
    static_recognizer_init(&r, 0.85f);
    GestureFrame f1 = {0}, f2 = {0};
    f1[0].x = 0.0f; f1[0].y = 0.0f;
    f1[9].x = 0.1f; f1[9].y = 0.0f;
    f2[0].x = 0.5f; f2[0].y = 0.5f;
    f2[9].x = 0.6f; f2[9].y = 0.5f;
    assert(static_recognizer_add_template(&r, "dup", f1) == 0);
    assert(static_recognizer_add_template(&r, "dup", f2) == 0);
    assert(r.count == 2);
    /* Both names stored correctly */
    assert(strcmp(r.templates[0].name, "dup") == 0);
    assert(strcmp(r.templates[1].name, "dup") == 0);
}

/* ------------------------------------------------------------------ */
/*  Same template name twice — dynamic side                             */
/* ------------------------------------------------------------------ */
static void test_dynamic_same_name_twice(void) {
    DynamicRecognizer r;
    dynamic_recognizer_init(&r, 0.04f, 60);
    GestureFrame seq1[10] = {0}, seq2[10] = {0};
    for (int i = 0; i < 10; i++) {
        seq1[i][0].x = (float)i * 0.01f;
        seq1[i][4].x = (float)i * 0.01f + 0.05f;
        seq2[i][0].x = (float)i * 0.02f;
        seq2[i][4].x = (float)i * 0.02f + 0.05f;
    }
    assert(dynamic_recognizer_add_template(&r, "dup", seq1, 10) == 0);
    assert(dynamic_recognizer_add_template(&r, "dup", seq2, 10) == 0);
    assert(r.count == 2);
    assert(strcmp(r.templates[0].name, "dup") == 0);
    assert(strcmp(r.templates[1].name, "dup") == 0);
}

/* ------------------------------------------------------------------ */
/*  Dynamic recognizer: add_template with frame_count < 2 returns -1   */
/* ------------------------------------------------------------------ */
static void test_dynamic_add_frame_count_one(void) {
    DynamicRecognizer r;
    dynamic_recognizer_init(&r, 0.04f, 60);
    GestureFrame seq[2] = {0};  /* only 1 meaningful frame */
    assert(dynamic_recognizer_add_template(&r, "t", seq, 1) == -1);
    assert(r.count == 0);
}

int main(void) {
    printf("test_recognizer\n");
    RUN_TEST(test_static_self_match);
    RUN_TEST(test_dynamic_self_match);
    RUN_TEST(test_static_empty_recognizer);
    RUN_TEST(test_dynamic_no_match);
    RUN_TEST(test_dynamic_empty_recognizer);
    RUN_TEST(test_static_too_many_templates);
    RUN_TEST(test_dynamic_too_many_templates);
    RUN_TEST(test_dynamic_zero_frame_query);
    RUN_TEST(test_dynamic_single_frame_query);
    RUN_TEST(test_static_negative_threshold);
    RUN_TEST(test_dynamic_negative_threshold);
    RUN_TEST(test_static_same_name_twice);
    RUN_TEST(test_dynamic_same_name_twice);
    RUN_TEST(test_dynamic_add_frame_count_one);
    return 0;
}
