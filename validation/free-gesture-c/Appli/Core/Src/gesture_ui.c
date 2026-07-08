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

/* ---------------------------------------------------------------------------
 * BSP GPIO helpers – we drive LED and buzzer directly here rather than
 * pulling in the full BSP modules, keeping this translation unit minimal.
 * The macros match the ALIENTEK led.h / beep.h definitions exactly.
 * ---------------------------------------------------------------------------
 * Pin assignments (from schematics):
 *   LED0 = PG10  (active low)
 *   BEEP = PD3   (active high)
 */

#include "main.h"   /* HAL_GPIO_WritePin, GPIOG, GPIO_PIN_10 etc. */

/* LED0 (active-low) ------------------------------------------------------- */
#define UI_LED0_PORT  GPIOG
#define UI_LED0_PIN   GPIO_PIN_10
#define ui_led0_on()    HAL_GPIO_WritePin(UI_LED0_PORT, UI_LED0_PIN, GPIO_PIN_RESET)
#define ui_led0_off()   HAL_GPIO_WritePin(UI_LED0_PORT, UI_LED0_PIN, GPIO_PIN_SET)

/* Buzzer (active-high) ---------------------------------------------------- */
#define UI_BEEP_PORT  GPIOD
#define UI_BEEP_PIN   GPIO_PIN_3
#define ui_beep_on()    HAL_GPIO_WritePin(UI_BEEP_PORT, UI_BEEP_PIN, GPIO_PIN_SET)
#define ui_beep_off()   HAL_GPIO_WritePin(UI_BEEP_PORT, UI_BEEP_PIN, GPIO_PIN_RESET)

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
#define UI_LINE_SCORE      4  /* Recognition score (if matched)  */

/* ---------------------------------------------------------------------------
 * Helper: blocking delay (simple spin-loop for short intervals)
 * ---------------------------------------------------------------------------
 * On STM32N647 at ~600 MHz a trivial loop gives roughly microsecond
 * granularity.  This is only used for brief LED/buzzer pulse timing.
 */

static void ui_delay_ms(uint32_t ms)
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
 * ---------------------------------------------------------------------------
 */

void gesture_ui_init(void)
{
    /* Clear the FG overlay layer – UTIL_LCD was configured for layer 1
     * by app_lcd_init(). */
    UTIL_LCD_Clear(UTIL_LCD_COLOR_BLACK);

    /* Ensure LED and buzzer are OFF */
    ui_led0_off();
    ui_beep_off();
}

void gesture_ui_show_state(GestureMode mode, GesturePhase phase,
                           const char *label, float score, int recording)
{
    const char *mode_str  = (mode == GESTURE_MODE_STATIC)  ? "STATIC"  : "DYNAMIC";
    const char *phase_str = (phase == GESTURE_PHASE_RECORD) ? "RECORD" : "RECOGNIZE";
    const char *rec_str   = recording ? " [REC]" : "";

    if ((label != NULL) && (score >= 0.0f))
    {
        /* Matched: show label + score */
        int pct = (int)(score * 100.0f);
        UTIL_LCDEx_PrintfAtLine(UI_LINE_MODE, "%-4s | %-9s | %s (%d%%)%s",
                                mode_str, phase_str, label, pct, rec_str);
    }
    else
    {
        /* No match (or label is NULL) */
        UTIL_LCDEx_PrintfAtLine(UI_LINE_MODE, "%-4s | %-9s | ---%s",
                                mode_str, phase_str, rec_str);
    }
}

void gesture_ui_show_message(const char *msg)
{
    /* Clear the message line first, then print */
    UTIL_LCD_ClearStringLine(UI_LINE_MESSAGE);
    UTIL_LCDEx_PrintfAtLine(UI_LINE_MESSAGE, "%s", msg);
}

void gesture_ui_show_recording_count(int frames)
{
    UTIL_LCDEx_PrintfAtLine(UI_LINE_REC_COUNT, "Frames: %d", frames);
}

/* ---------------------------------------------------------------------------
 * Feedback helpers – brief LED / buzzer pulses
 * ---------------------------------------------------------------------------
 * Each function produces a distinct physical pattern so the operator can
 * tell success / record / error apart without looking at the screen.
 */

void gesture_ui_feedback_ok(void)
{
    /* Single short LED pulse (~80 ms) */
    ui_led0_on();
    ui_delay_ms(80);
    ui_led0_off();
}

void gesture_ui_feedback_record(void)
{
    /* Two quick LED blinks to indicate recording toggle */
    ui_led0_on();   ui_delay_ms(60);  ui_led0_off();
    ui_delay_ms(60);
    ui_led0_on();   ui_delay_ms(60);  ui_led0_off();
}

void gesture_ui_feedback_error(void)
{
    /* Long LED pulse + buzzer beep (~200 ms) */
    ui_led0_on();
    ui_beep_on();
    ui_delay_ms(200);
    ui_beep_off();
    ui_led0_off();
}
