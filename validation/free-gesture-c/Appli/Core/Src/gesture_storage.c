#include "gesture_storage.h"
#include "ff.h"
#include <stdio.h>
#include <string.h>

#define GESTURE_MAGIC "GEST"
#define GESTURE_VERSION 1

/* Binary format uses target-native (little-endian) float representation
 * and is NOT portable across endianness — deliberate for STM32N6 speed. */
#define CHECK_FREAD(n)  do { if (r != FR_OK || br != (n)) { f_close(&f); return -1; } } while(0)
#define CHECK_FWRITE(n) do { if (r != FR_OK || bw != (n)) { f_close(&f); return -1; } } while(0)

static FATFS gesture_fs;

int gesture_storage_init(void) {
    FRESULT r = f_mount(&gesture_fs, "1:", 1);
    if (r == FR_NO_FILESYSTEM) {
        BYTE work[FF_MAX_SS];
        r = f_mkfs("1:", NULL, work, FF_MAX_SS);
        if (r == FR_OK) r = f_mount(&gesture_fs, "1:", 1);
    }
    return (r == FR_OK) ? 0 : -1;
}

/** Case-insensitive ".gst" suffix check. */
static int _endswith_gst(const char *s, size_t len) {
    if (len < 4) return 0;
    s += len - 4;
    return s[0] == '.' &&
           (s[1] == 'g' || s[1] == 'G') &&
           (s[2] == 's' || s[2] == 'S') &&
           (s[3] == 't' || s[3] == 'T');
}

static int _load_template_file(const char *path, StaticRecognizer *sr, DynamicRecognizer *dr) {
    FIL f;
    FRESULT r = f_open(&f, path, FA_READ);
    if (r != FR_OK) return -1;

    UINT br;
    char magic[4];
    r = f_read(&f, magic, 4, &br);
    if (r != FR_OK || br != 4 || memcmp(magic, GESTURE_MAGIC, 4) != 0) {
        f_close(&f); return -1;
    }

    uint8_t version = 0, name_len = 0, mode = 0;
    uint32_t frame_count = 0;

    r = f_read(&f, &version, 1, &br);   CHECK_FREAD(1);
    if (version != GESTURE_VERSION) { f_close(&f); return -1; }

    r = f_read(&f, &name_len, 1, &br);  CHECK_FREAD(1);

    char name[64] = {0};
    if (name_len >= sizeof(name)) name_len = sizeof(name) - 1;
    r = f_read(&f, name, name_len, &br); CHECK_FREAD(name_len);
    name[name_len] = '\0';

    r = f_read(&f, &mode, 1, &br);      CHECK_FREAD(1);
    if (mode != GESTURE_MODE_STATIC && mode != GESTURE_MODE_DYNAMIC) {
        f_close(&f); return -1;
    }

    r = f_read(&f, &frame_count, 4, &br); CHECK_FREAD(4);
    if (frame_count == 0 || frame_count > GESTURE_MAX_TEMPLATE_FRAMES) {
        f_close(&f); return -1;
    }

    static GestureFrame frames[GESTURE_MAX_TEMPLATE_FRAMES];
    for (uint32_t i = 0; i < frame_count; i++) {
        for (int j = 0; j < GESTURE_LANDMARK_COUNT; j++) {
            r = f_read(&f, &frames[i][j].x, sizeof(float), &br); CHECK_FREAD(sizeof(float));
            r = f_read(&f, &frames[i][j].y, sizeof(float), &br); CHECK_FREAD(sizeof(float));
            r = f_read(&f, &frames[i][j].z, sizeof(float), &br); CHECK_FREAD(sizeof(float));
        }
        if (mode == GESTURE_MODE_STATIC) break;  /* static: only need frame 0 */
    }

    f_close(&f);

    if (mode == GESTURE_MODE_STATIC) {
        static_recognizer_add_template(sr, name, frames[0]);
    } else {
        dynamic_recognizer_add_template(dr, name, frames, frame_count);
    }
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
        if (_endswith_gst(info.fname, len)) {
            char full_path[320];
            if (snprintf(full_path, sizeof(full_path), "%s/%s", path, info.fname) >= (int)sizeof(full_path))
                continue;  /* path too long, skip silently */
            _load_template_file(full_path, sr, dr);
        }
    }
    f_closedir(&dir);
    return 0;
}

int gesture_storage_save_template(const char *path, const char *name, GestureMode mode,
                                  const GestureFrame *frames, int frame_count) {
    /* Validate inputs and mode. */
    if (path == NULL || name == NULL || frames == NULL) return -1;
    if (frame_count <= 0 || frame_count > GESTURE_MAX_TEMPLATE_FRAMES) return -1;
    if (mode != GESTURE_MODE_STATIC && mode != GESTURE_MODE_DYNAMIC) return -1;

    FIL f;
    FRESULT r = f_open(&f, path, FA_CREATE_ALWAYS | FA_WRITE);
    if (r != FR_OK) return -1;

    UINT bw;
    uint8_t version = GESTURE_VERSION;
    uint8_t name_len = (uint8_t)strlen(name);
    /* Cap at 63 — StaticTemplate.name / DynamicTemplate.name is char[64]. */
    if (name_len > 63) name_len = 63;
    uint8_t mode_byte = (uint8_t)mode;
    uint32_t fc = (uint32_t)frame_count;

    r = f_write(&f, GESTURE_MAGIC, 4, &bw);              CHECK_FWRITE(4);
    r = f_write(&f, &version, 1, &bw);                   CHECK_FWRITE(1);
    r = f_write(&f, &name_len, 1, &bw);                  CHECK_FWRITE(1);
    r = f_write(&f, name, name_len, &bw);                CHECK_FWRITE(name_len);
    r = f_write(&f, &mode_byte, 1, &bw);                 CHECK_FWRITE(1);
    r = f_write(&f, &fc, 4, &bw);                        CHECK_FWRITE(4);

    for (int i = 0; i < frame_count; i++) {
        for (int j = 0; j < GESTURE_LANDMARK_COUNT; j++) {
            r = f_write(&f, &frames[i][j].x, sizeof(float), &bw); CHECK_FWRITE(sizeof(float));
            r = f_write(&f, &frames[i][j].y, sizeof(float), &bw); CHECK_FWRITE(sizeof(float));
            r = f_write(&f, &frames[i][j].z, sizeof(float), &bw); CHECK_FWRITE(sizeof(float));
        }
    }
    f_close(&f);
    return 0;
}
