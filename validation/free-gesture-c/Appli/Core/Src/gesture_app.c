/**
 * @file        gesture_app.c
 * @brief       Gesture recognition application — integrates gesture_core,
 *              gesture_storage, gesture_ui, and gesture_button into the
 *              995 AI Hand Landmarks DP-thread pipeline.
 *
 *              One instance of this module is owned by the 995 app.c:
 *                - gesture_app_init()     called once at boot
 *                - gesture_app_process_landmarks()  called each frame when a
 *                    hand is detected (from DP thread)
 *                - gesture_app_poll_buttons()       called each frame (from DP
 *                    thread, after process_landmarks)
 *                - gesture_app_redraw()   called once per frame from the
 *                    display path, after the 995 skeleton/text are drawn
 */

#include "gesture_app.h"
#include "gesture_core/recognizer.h"
#include "gesture_core/recorder.h"
#include "gesture_core/landmarks.h"
#include "gesture_ui.h"
#include "gesture_button.h"
#include "gesture_storage.h"
#include "main.h"       /* HAL_GetTick */
#include "ff.h"         /* FatFS: f_opendir, f_readdir, FILINFO */
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>

/* ---------------------------------------------------------------------------
 * Constants
 * ------------------------------------------------------------------------- */
#define GESTURE_APP_TEMPLATE_DIR      "1:/gestures"
#define GESTURE_APP_DYNAMIC_WINDOW    60
#define GESTURE_APP_DYNAMIC_STEP      3
#define GESTURE_APP_DYNAMIC_COOLDOWN_MS 1000
#define GESTURE_APP_MESSAGE_MS        2000

/* ---------------------------------------------------------------------------
 * Static state
 * ------------------------------------------------------------------------- */
static struct {
    StaticRecognizer  static_r;
    DynamicRecognizer dynamic_r;
    GestureRecorder   recorder;

    GestureMode  mode;       /* STATIC or DYNAMIC */
    GesturePhase phase;      /* RECORD or RECOGNIZE */
    int          recording;  /* 1 when recorder.state == GESTURE_RECORDER_RECORDING */

    /* Dynamic recognition: sliding window */
    GestureFrame window[GESTURE_APP_DYNAMIC_WINDOW];
    int          window_count;   /* frames in window, clamped to WINDOW */
    int          window_head;    /* circular-buffer insert index */

    /* Dynamic recognition: rate-limiting */
    int      dynamic_step_counter;     /* fires every DYNAMIC_STEP frames */
    uint32_t cooldown_ms;              /* last dynamic match tick */

    /* Latest result for the UI */
    const char *last_label;   /* template name, or NULL */
    float       last_score;

    /* Timed message overlay */
    const char *message;
    uint32_t    message_until_ms;

    /* Latest recording frame count for UI */
    uint32_t last_rec_count;

    /* Stack-safe buffers for sequence assembly and recording save */
    GestureFrame seq_buf[GESTURE_APP_DYNAMIC_WINDOW];
    GestureFrame save_buf[GESTURE_RECORDER_MAX_FRAMES];
} s;

/* ---------------------------------------------------------------------------
 * Helpers
 * ------------------------------------------------------------------------- */

/** Store a formatted message that auto-clears after GESTURE_APP_MESSAGE_MS.
 *  Thread-safe only when called from DP thread (which all our callers are). */
static void set_message(const char *fmt, ...)
{
    static char buf[80];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    s.message = buf;
    s.message_until_ms = HAL_GetTick() + GESTURE_APP_MESSAGE_MS;
}

/** Scan for the next available gesture_NNN.gst filename on the SD card.
 *  @param path   [out] full path, e.g. "1:/gestures/gesture_003.gst"
 *  @param name   [out] base name, e.g. "gesture_003"
 *  @param path_sz, name_sz  buffer sizes
 *  @return 0 on success, -1 on I/O error. */
static int find_next_template_name(char *path, size_t path_sz,
                                   char *name, size_t name_sz)
{
    DIR     dir;
    FILINFO fno;
    int     max_num = 0;
    int     ret     = -1;

    if (f_opendir(&dir, GESTURE_APP_TEMPLATE_DIR) != FR_OK)
    {
        return -1;
    }

    while (1)
    {
        if (f_readdir(&dir, &fno) != FR_OK || fno.fname[0] == '\0')
        {
            break;
        }
        /* Match "gesture_NNN.gst" where NNN is a decimal number */
        if (strncmp(fno.fname, "gesture_", 8) == 0)
        {
            const char *ext = strstr(fno.fname, ".gst");
            if (ext != NULL)
            {
                int num = atoi(fno.fname + 8);
                if (num > max_num)
                {
                    max_num = num;
                }
            }
        }
    }

    if (f_closedir(&dir) == FR_OK)
    {
        int next = max_num + 1;
        snprintf(name, name_sz, "gesture_%03d", next);
        snprintf(path, path_sz, "%s/%s.gst", GESTURE_APP_TEMPLATE_DIR, name);
        ret = 0;
    }

    return ret;
}

/* ---------------------------------------------------------------------------
 * Public API
 * ------------------------------------------------------------------------- */

int gesture_app_init(void)
{
    /* Clear all state */
    memset(&s, 0, sizeof(s));

    /* Defaults */
    s.mode  = GESTURE_MODE_STATIC;
    s.phase = GESTURE_PHASE_RECOGNIZE;

    /* Initialise sub-modules */
    static_recognizer_init(&s.static_r, 0.7f);
    dynamic_recognizer_init(&s.dynamic_r, 0.7f, GESTURE_APP_DYNAMIC_WINDOW);
    gesture_recorder_init(&s.recorder);
    gesture_ui_init();
    gesture_button_init();
    gesture_storage_init();
    gesture_storage_load_templates(&s.static_r, &s.dynamic_r,
                                   GESTURE_APP_TEMPLATE_DIR);

    gesture_ui_feedback_trigger(GESTURE_UI_FEEDBACK_OK);   /* brief boot feedback */
    return 0;
}

void gesture_app_process_landmarks(const ld_point_t *ld_landmarks)
{
    GestureFrame frame;
    int i, use_frames, idx;

    /* Build a GestureFrame from the 995 ld_point_t array.
     * Mirror x so the user's right hand maps to the screen right. */
    for (i = 0; i < GESTURE_LANDMARK_COUNT; i++)
    {
        frame[i].x = 1.0f - ld_landmarks[i].x;
        frame[i].y = ld_landmarks[i].y;
        frame[i].z = 0.0f;
    }

    /* ---- Recording path ------------------------------------------------- */
    if (s.phase == GESTURE_PHASE_RECORD)
    {
        gesture_recorder_feed_frame(&s.recorder, frame);
        s.last_rec_count = s.recorder.frame_count;
        return;
    }

    /* ---- Static recognition --------------------------------------------- */
    if (s.mode == GESTURE_MODE_STATIC)
    {
        s.last_label = static_recognizer_recognize(&s.static_r, frame);
        /* static_recognizer_recognize returns name or NULL; score is the
         * internal threshold when name is returned. */
        s.last_score = (s.last_label != NULL) ? s.static_r.threshold : 0.0f;
        return;
    }

    /* ---- Dynamic recognition -------------------------------------------- */
    /* Insert into ring buffer */
    s.window[s.window_head] = frame;
    s.window_head = (s.window_head + 1) % GESTURE_APP_DYNAMIC_WINDOW;
    if (s.window_count < GESTURE_APP_DYNAMIC_WINDOW)
    {
        s.window_count++;
    }

    s.dynamic_step_counter++;
    if (s.dynamic_step_counter < GESTURE_APP_DYNAMIC_STEP)
    {
        return;  /* nothing to do this frame */
    }
    s.dynamic_step_counter = 0;

    /* Rate-limit: respect cooldown between successive dynamic matches */
    uint32_t now = HAL_GetTick();
    if (now - s.cooldown_ms < GESTURE_APP_DYNAMIC_COOLDOWN_MS)
    {
        return;
    }

    /* Build a contiguous sequence from the ring buffer using the
     * stack-safe s.seq_buf instead of a local VLAs.
     * Clamp to dynamic_r.max_frames (the template's upper bound). */
    use_frames = s.window_count;
    if (use_frames > s.dynamic_r.max_frames)
    {
        use_frames = s.dynamic_r.max_frames;
    }

    for (i = 0; i < use_frames; i++)
    {
        idx = (s.window_head - use_frames + i + GESTURE_APP_DYNAMIC_WINDOW)
              % GESTURE_APP_DYNAMIC_WINDOW;
        s.seq_buf[i] = s.window[idx];
    }

    s.last_label = dynamic_recognizer_recognize(&s.dynamic_r, s.seq_buf, use_frames);
    if (s.last_label != NULL)
    {
        s.last_score  = s.dynamic_r.threshold;
        s.cooldown_ms = now;
    }
}

void gesture_app_poll_buttons(void)
{
    uint32_t events = 0;

    gesture_button_poll(&events);
    if (events == 0)
    {
        return;
    }

    if (events & GESTURE_BUTTON_EVT_MODE)
    {
        /* Toggle STATIC / DYNAMIC */
        s.mode = gesture_recorder_toggle_mode(&s.recorder);
        s.mode = (s.mode == GESTURE_MODE_STATIC) ? GESTURE_MODE_STATIC
                                                  : GESTURE_MODE_DYNAMIC;
        gesture_ui_feedback_trigger(GESTURE_UI_FEEDBACK_OK);
    }

    if (events & GESTURE_BUTTON_EVT_PHASE)
    {
        /* Toggle RECORD / RECOGNIZE */
        s.phase = gesture_recorder_toggle_phase(&s.recorder);
        s.phase = (s.phase == GESTURE_PHASE_RECORD) ? GESTURE_PHASE_RECORD
                                                     : GESTURE_PHASE_RECOGNIZE;
        gesture_ui_feedback_trigger(GESTURE_UI_FEEDBACK_OK);
    }

    if (events & GESTURE_BUTTON_EVT_RECORD)
    {
        if (s.phase == GESTURE_PHASE_RECORD)
        {
            if (s.recorder.state == GESTURE_RECORDER_RECORDING)
            {
                /* Stop recording and save to SD card */
                int n = gesture_recorder_stop(&s.recorder, s.save_buf,
                                              GESTURE_RECORDER_MAX_FRAMES);
                s.recording = 0;
                if (n > 0)
                {
                    char path[128];
                    char name[64];
                    if (find_next_template_name(path, sizeof(path),
                                                name, sizeof(name)) == 0)
                    {
                        /* Check save return value so we don't report success
                         * on a failed write. */
                        if (gesture_storage_save_template(path, name,
                                                          s.mode,
                                                          s.save_buf, n) == 0)
                        {
                            /* Reload recognizers so new template is live */
                            gesture_storage_load_templates(&s.static_r,
                                                           &s.dynamic_r,
                                                           GESTURE_APP_TEMPLATE_DIR);
                            set_message("Saved %s", name);
                        }
                        else
                        {
                            set_message("Save failed");
                        }
                    }
                    else
                    {
                        set_message("Save failed");
                    }
                }
                gesture_ui_feedback_trigger(GESTURE_UI_FEEDBACK_OK);
            }
            else
            {
                /* Start new recording */
                gesture_recorder_start(&s.recorder);
                s.recording = 1;
                gesture_ui_feedback_trigger(GESTURE_UI_FEEDBACK_RECORD);
            }
        }
    }
}

void gesture_app_redraw(void)
{
    /* Drive the non-blocking feedback state machine once per frame */
    gesture_ui_feedback_update();

    /* Auto-clear timed message */
    if (s.message != NULL && HAL_GetTick() >= s.message_until_ms)
    {
        s.message = NULL;
    }

    gesture_ui_set_state(s.mode, s.phase, s.last_label, s.last_score,
                         s.recording);
    gesture_ui_set_recording_count((int)s.last_rec_count);
    gesture_ui_set_message(s.message);
    gesture_ui_redraw();
}
