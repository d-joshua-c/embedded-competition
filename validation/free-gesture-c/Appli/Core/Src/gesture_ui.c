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
 * Helper: blocking delay (simple spin-loop for short intervals)
 * ---------------------------------------------------------------------------
 * On STM32N647 at ~600 MHz a trivial loop gives roughly microsecond
 * granularity.  This is only used for brief LED/buzzer pulse timing.
 */

static void _ui_delay_ms(uint32_t ms)
{
    /* Approximate: Cortex-M55 at 600 MHz -> ~0.6 cycles/ns.
     * A tight NOP loop yields ~2 cycles/iteration, so 1 ms ≈ 300k iters.
     * This is a rough but adequate short-delay for feedback pulses. */
    for (uint32_t i = 0; i < (ms * 300000UL); i++)
    {
        __NOP();
    }
}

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
    app_lcd_draw_area_update();

    /* Ensure transparent back color so clears/text never hide the camera feed. */
    UTIL_LCD_SetBackColor(0x00000000);

    /* Full transparent clear of the FG overlay; preserves camera BG. */
    UTIL_LCD_Clear(0x00000000);

    /* Mode / phase / status line */
    const char *mode_str  = (ui_state.mode == GESTURE_MODE_STATIC)  ? "STATIC"  : "DYNAMIC";
    const char *phase_str = (ui_state.phase == GESTURE_PHASE_RECORD) ? "RECORD" : "RECOGNIZE";
    const char *rec_str   = ui_state.recording ? " [REC]" : "";

    if (ui_state.label != NULL)
    {
        int pct = (int)(ui_state.score * 100.0f);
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
 * Feedback helpers – brief LED / buzzer pulses
 * ---------------------------------------------------------------------------
 * Each function produces a distinct physical pattern so the operator can
 * tell success / record / error apart without looking at the screen.
 * These do NOT touch the LCD, so no app_lcd_draw_area_* wrapper is needed.
 */

void gesture_ui_feedback_ok(void)
{
    /* Single short LED pulse (~80 ms) */
    _ui_led0_on();
    _ui_delay_ms(80);
    _ui_led0_off();
}

void gesture_ui_feedback_record(void)
{
    /* Two quick LED blinks to indicate recording toggle */
    _ui_led0_on();   _ui_delay_ms(60);  _ui_led0_off();
    _ui_delay_ms(60);
    _ui_led0_on();   _ui_delay_ms(60);  _ui_led0_off();
}

void gesture_ui_feedback_error(void)
{
    /* Long LED pulse + buzzer beep (~200 ms) */
    _ui_led0_on();
    _ui_beep_on();
    _ui_delay_ms(200);
    _ui_beep_off();
    _ui_led0_off();
}
