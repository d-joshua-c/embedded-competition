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
