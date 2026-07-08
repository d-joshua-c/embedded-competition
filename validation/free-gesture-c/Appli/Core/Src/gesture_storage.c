#include "gesture_storage.h"
#include "ff.h"
#include <stdio.h>
#include <string.h>

#define GESTURE_MAGIC "GEST"
#define GESTURE_VERSION 1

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
    if (frame_count == 0 || frame_count > GESTURE_MAX_TEMPLATE_FRAMES) {
        f_close(&f); return -1;
    }
    GestureFrame frames[GESTURE_MAX_TEMPLATE_FRAMES];
    for (uint32_t i = 0; i < frame_count; i++) {
        for (int j = 0; j < GESTURE_LANDMARK_COUNT; j++) {
            f_read(&f, &frames[i][j].x, 4, &br);
            f_read(&f, &frames[i][j].y, 4, &br);
            f_read(&f, &frames[i][j].z, 4, &br);
        }
    }
    f_close(&f);
    if (mode == 0) {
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
        if (len > 4 && strcmp(&info.fname[len - 4], ".gst") == 0) {
            char full_path[128];
            snprintf(full_path, sizeof(full_path), "%s/%s", path, info.fname);
            _load_template_file(full_path, sr, dr);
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
