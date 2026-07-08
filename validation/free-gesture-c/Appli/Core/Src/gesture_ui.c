/**
 * @file        gesture_ui.c
 * @brief       UI and feedback module implementation.
 * @note        LCD text output uses the UTIL_LCD foreground overlay layer
 *              (initialized by app_lcd_init()).  LED and buzzer GPIOs are
 *              driven directly via the ALIENTEK BSP macros.
 *
 *              == Double-buffer design ==
 *              Callers store state via gesture_ui_set_*() functions and call
 *              gesture_ui_redraw() once per frame.  The redraw renders the
 *              entire FG overlay into one buffer and commits once, preventing
 *              flicker and crosstalk between status lines.
 *
 * Hardware map:
 *   LCD       - LTDC layer 1 (FG, ARGB4444), 800x480, Font20
 *   LED0      - PG10, active-low (0 = ON, 1 = OFF)
 *   Buzzer    - PD3 , active-high (1 = ON, 0 = OFF)
 */

#include "gesture_ui.h"
#include "stm32_lcd.h"
#include "stm32_lcd_ex.h"
#include "app_lcd.h"           /* app_lcd_draw_area_update / commit */
#include <string.h>            /* memset */

/* ---------------------------------------------------------------------------
 * BSP GPIO helpers – we drive LED and buzzer directly here rather than
 * pulling in the full BSP modules, keeping this translation unit minimal.
 * Pin assignments match the ATK-DNN647 schematic (LED0 PG10 active-low,
 * buzzer PD3 active-high).
 * ---------------------------------------------------------------------------
 */

#include "main.h"   /* HAL_GPIO_WritePin, GPIOG, GPIO_PIN_10 etc. */

/* LED0 (active-low) ------------------------------------------------------- */
#define UI_LED0_PORT  GPIOG
#define UI_LED0_PIN   GPIO_PIN_10
#define _ui_led0_on()    HAL_GPIO_WritePin(UI_LED0_PORT, UI_LED0_PIN, GPIO_PIN_RESET)
#define _ui_led0_off()   HAL_GPIO_WritePin(UI_LED0_PORT, UI_LED0_PIN, GPIO_PIN_SET)

/* Buzzer (active-high) ---------------------------------------------------- */
#define UI_BEEP_PORT  GPIOD
#define UI_BEEP_PIN   GPIO_PIN_3
#define _ui_beep_on()    HAL_GPIO_WritePin(UI_BEEP_PORT, UI_BEEP_PIN, GPIO_PIN_SET)
#define _ui_beep_off()   HAL_GPIO_WritePin(UI_BEEP_PORT, UI_BEEP_PIN, GPIO_PIN_RESET)

/* ---------------------------------------------------------------------------
 * LCD layout constants
 * ---------------------------------------------------------------------------
 * The display is 800x480.  We draw on the FG overlay layer (layer 1) which
 * app_lcd_init() has already configured for UTIL_LCD with Font20.
 *
 * LINE(n) is a macro from stm32_lcd.h that computes pixel Y from line
 * number using the current font height (20 px for Font20).  COL(n)
 * is defined in stm32_lcd_ex.h and works the same way for the X axis.
 *
 * We reserve the first few lines for status and messages.  Line 1 is
 * intentionally left blank (breathing room below the top edge).
 */

#define UI_LINE_MODE       0  /* Mode / phase / status           */
#define UI_LINE_MESSAGE    2  /* One-shot status messages        */
#define UI_LINE_REC_COUNT  3  /* Recording frame counter         */

/* ---------------------------------------------------------------------------
 * Static state – accumulated by setter calls, consumed by redraw.
 * ---------------------------------------------------------------------------
 * All fields are zero-initialised by gesture_ui_init().
 */

static struct {
    GestureMode mode;
    GesturePhase phase;
    const char *label;
    float score;
    int recording;
    const char *message;
    int rec_count;
} ui_state;

/* ---------------------------------------------------------------------------
 * Non-blocking feedback state machine
 * ---------------------------------------------------------------------------
 * Replaces the old busy-wait _ui_delay_ms() approach.  The display thread
 * calls gesture_ui_feedback_update() once per frame; patterns are triggered
 * by gesture_ui_feedback_trigger() and run in the background without
 * blocking the DP thread.
 */

typedef enum {
    FB_IDLE = 0,
    FB_OK,
    FB_RECORD_P1_ON,   /* first pulse on */
    FB_RECORD_P1_OFF,  /* first pulse off */
    FB_RECORD_P2_ON,   /* second pulse on */
    FB_ERROR
} fb_state_t;

static struct {
    fb_state_t state;
    uint32_t   start_ms;
} s_fb = {0};

/* ---------------------------------------------------------------------------
 * Public API
 * ---------------------------------------------------------------------------
 * The single redraw function renders all text into the FG overlay and
 * commits once, avoiding flicker from multiple update/commit cycles.
 */

void gesture_ui_init(void)
{
    memset(&ui_state, 0, sizeof(ui_state));

    app_lcd_draw_area_update();

    /* Set transparent back color so line clears don't hide the camera feed. */
    UTIL_LCD_SetBackColor(0x00000000);

    /* Clear the FG overlay layer with a transparent fill (alpha = 0) so the
     * camera feed on layer 0 (BG) remains visible beneath our text. */
    UTIL_LCD_Clear(0x00000000);

    /* Ensure LED and buzzer are OFF */
    _ui_led0_off();
    _ui_beep_off();

    app_lcd_draw_area_commit();
}

void gesture_ui_set_state(GestureMode mode, GesturePhase phase,
                          const char *label, float score, int recording)
{
    ui_state.mode = mode;
    ui_state.phase = phase;
    ui_state.label = label;
    ui_state.score = score;
    ui_state.recording = recording;
}

void gesture_ui_set_message(const char *msg)
{
    ui_state.message = msg;
}

void gesture_ui_set_recording_count(int frames)
{
    ui_state.rec_count = frames;
}

void gesture_ui_redraw(void)
{
    const char *mode_str;
    const char *phase_str;
    const char *rec_str;
    int pct;
    int clear_h;

    /* The caller has already done app_lcd_draw_area_update() and cleared the
     * FG overlay.  We only draw our text lines on top.  Do NOT issue another
     * update() or Clear() here — the 995 skeleton / status text is drawn into
     * the same FG layer between our caller's update and this call.
     */

    /* Ensure transparent back color so text rendering never hides the camera. */
    UTIL_LCD_SetBackColor(0x00000000);

    /* Clear only the line region we occupy so stale text doesn't linger.
     * The remaining FG content (skeleton, bounding boxes, etc.) is preserved. */
    clear_h = LINE(UI_LINE_REC_COUNT + 1) - LINE(UI_LINE_MODE);
    UTIL_LCD_FillRect(0, LINE(UI_LINE_MODE), LCD_FG_WIDTH, clear_h,
                      0x00000000);

    /* Mode / phase / status line */
    mode_str  = (ui_state.mode == GESTURE_MODE_STATIC)  ? "STATIC"  : "DYNAMIC";
    phase_str = (ui_state.phase == GESTURE_PHASE_RECORD) ? "RECORD" : "RECOGNIZE";
    rec_str   = ui_state.recording ? " [REC]" : "";

    if (ui_state.label != NULL)
    {
        pct = (int)(ui_state.score * 100.0f);
        if (pct < 0) pct = 0;
        if (pct > 100) pct = 100;
        UTIL_LCDEx_PrintfAtLine(UI_LINE_MODE, "%-4s | %-9s | %s (%d%%)%s",
                                mode_str, phase_str, ui_state.label, pct, rec_str);
    }
    else
    {
        UTIL_LCDEx_PrintfAtLine(UI_LINE_MODE, "%-4s | %-9s | ---%s",
                                mode_str, phase_str, rec_str);
    }

    /* Message line (if any) */
    if (ui_state.message != NULL) {
        UTIL_LCDEx_PrintfAtLine(UI_LINE_MESSAGE, "%s", ui_state.message);
    }

    /* Recording frame count */
    UTIL_LCDEx_PrintfAtLine(UI_LINE_REC_COUNT, "Frames: %d", ui_state.rec_count);

    app_lcd_draw_area_commit();
}

/* ---------------------------------------------------------------------------
 * Feedback helpers – non-blocking LED / buzzer patterns
 * ---------------------------------------------------------------------------
 * gesture_ui_feedback_trigger() kicks off a pattern and returns immediately.
 * gesture_ui_feedback_update() is called once per frame to advance the
 * state machine; no blocking loops, no DP thread stalls.
 */

void gesture_ui_feedback_trigger(gesture_ui_feedback_t type)
{
    s_fb.start_ms = HAL_GetTick();
    switch (type) {
    case GESTURE_UI_FEEDBACK_OK:
        s_fb.state = FB_OK;
        _ui_led0_on();
        break;
    case GESTURE_UI_FEEDBACK_RECORD:
        s_fb.state = FB_RECORD_P1_ON;
        _ui_led0_on();
        break;
    case GESTURE_UI_FEEDBACK_ERROR:
        s_fb.state = FB_ERROR;
        _ui_led0_on();
        _ui_beep_on();
        break;
    default:
        s_fb.state = FB_IDLE;
        break;
    }
}

void gesture_ui_feedback_update(void)
{
    uint32_t elapsed = HAL_GetTick() - s_fb.start_ms;
    switch (s_fb.state) {
    case FB_OK:
        if (elapsed >= 80) {
            _ui_led0_off();
            s_fb.state = FB_IDLE;
        }
        break;
    case FB_RECORD_P1_ON:
        if (elapsed >= 60) {
            _ui_led0_off();
            s_fb.start_ms = HAL_GetTick();
            s_fb.state = FB_RECORD_P1_OFF;
        }
        break;
    case FB_RECORD_P1_OFF:
        if (elapsed >= 60) {
            _ui_led0_on();
            s_fb.start_ms = HAL_GetTick();
            s_fb.state = FB_RECORD_P2_ON;
        }
        break;
    case FB_RECORD_P2_ON:
        if (elapsed >= 60) {
            _ui_led0_off();
            s_fb.state = FB_IDLE;
        }
        break;
    case FB_ERROR:
        if (elapsed >= 200) {
            _ui_beep_off();
            _ui_led0_off();
            s_fb.state = FB_IDLE;
        }
        break;
    default:
        break;
    }
}
