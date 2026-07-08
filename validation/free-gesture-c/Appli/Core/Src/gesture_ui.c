/**
 * @file        gesture_ui.c
 * @brief       UI and feedback module implementation.
 * @note        LCD text output uses the UTIL_LCD foreground overlay layer
 *              (initialized by app_lcd_init()).  LED and buzzer GPIOs are
 *              driven directly via the ALIENTEK BSP macros.
 *
 * Hardware map:
 *   LCD       - LTDC layer 1 (FG, ARGB4444), 800×480, Font20
 *   LED0      - PG10, active-low (0 = ON, 1 = OFF)
 *   Buzzer    - PD3 , active-high (1 = ON, 0 = OFF)
 */

#include "gesture_ui.h"
#include "stm32_lcd.h"
#include "stm32_lcd_ex.h"
#include "app_lcd.h"           /* app_lcd_draw_area_update / commit */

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
 * The display is 800×480.  We draw on the FG overlay layer (layer 1) which
 * app_lcd_init() has already configured for UTIL_LCD with Font20.
 *
 * LINE(n) is a macro from stm32_lcd.h that computes pixel Y from line
 * number using the current font height (20 px for Font20).  COL(n)
 * is defined in stm32_lcd_ex.h and works the same way for the X axis.
 *
 * We reserve the first few lines for status and messages.
 */

#define UI_LINE_MODE       0  /* Mode / phase / status           */
#define UI_LINE_MESSAGE    2  /* One-shot status messages        */
#define UI_LINE_REC_COUNT  3  /* Recording frame counter         */

/* ---------------------------------------------------------------------------
 * Helper: blocking delay (simple spin-loop for short intervals)
 * ---------------------------------------------------------------------------
 * On STM32N647 at ~600 MHz a trivial loop gives roughly microsecond
 * granularity.  This is only used for brief LED/buzzer pulse timing.
 */

static void _ui_delay_ms(uint32_t ms)
{
    /* Approximate: Cortex-M55 at 600 MHz → ~0.6 cycles/ns.
     * A tight NOP loop yields ~2 cycles/iteration, so 1 ms ≈ 300k iters.
     * This is a rough but adequate short-delay for feedback pulses. */
    for (uint32_t i = 0; i < (ms * 300000UL); i++)
    {
        __NOP();
    }
}

/* ---------------------------------------------------------------------------
 * Public API
 *
 * All draw functions are wrapped in app_lcd_draw_area_update() /
 * app_lcd_draw_area_commit() to flush the D-cache and reload the LTDC,
 * ensuring the FG overlay is visible after every write.
 * ---------------------------------------------------------------------------
 */

void gesture_ui_init(void)
{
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

void gesture_ui_show_state(GestureMode mode, GesturePhase phase,
                           const char *label, float score, int recording)
{
    app_lcd_draw_area_update();

    const char *mode_str  = (mode == GESTURE_MODE_STATIC)  ? "STATIC"  : "DYNAMIC";
    const char *phase_str = (phase == GESTURE_PHASE_RECORD) ? "RECORD" : "RECOGNIZE";
    const char *rec_str   = recording ? " [REC]" : "";

    if (label != NULL)      /* score is implicitly valid when label is non-NULL */
    {
        /* Matched: show label + score (clamped to 0–100%). */
        int pct = (int)(score * 100.0f);
        if (pct < 0) pct = 0;
        if (pct > 100) pct = 100;
        UTIL_LCD_ClearStringLine(UI_LINE_MODE);
        UTIL_LCDEx_PrintfAtLine(UI_LINE_MODE, "%-4s | %-9s | %s (%d%%)%s",
                                mode_str, phase_str, label, pct, rec_str);
    }
    else
    {
        /* No match (label is NULL) */
        UTIL_LCD_ClearStringLine(UI_LINE_MODE);
        UTIL_LCDEx_PrintfAtLine(UI_LINE_MODE, "%-4s | %-9s | ---%s",
                                mode_str, phase_str, rec_str);
    }

    app_lcd_draw_area_commit();
}

void gesture_ui_show_message(const char *msg)
{
    if (msg == NULL) return;

    app_lcd_draw_area_update();

    /* Clear the message line first, then print */
    UTIL_LCD_ClearStringLine(UI_LINE_MESSAGE);
    UTIL_LCDEx_PrintfAtLine(UI_LINE_MESSAGE, "%s", msg);

    app_lcd_draw_area_commit();
}

void gesture_ui_show_recording_count(int frames)
{
    app_lcd_draw_area_update();

    UTIL_LCD_ClearStringLine(UI_LINE_REC_COUNT);
    UTIL_LCDEx_PrintfAtLine(UI_LINE_REC_COUNT, "Frames: %d", frames);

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
