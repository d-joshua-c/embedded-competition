/**
  ******************************************************************************
  * @file    gesture_button.c
  * @brief   Button polling implementation for KEY0(PC6), KEY1(PD1), KEY2(PG11).
  *
  *          Debounce state machine per button:
  *            IDLE     → waiting for press (stable high)
  *            DEBOUNCE → counting consecutive active-low samples
  *            PRESSED  → press confirmed, event latched (one-shot)
  *            RELEASE  → waiting for release back to idle
  *
  *          At ~10 ms poll intervals the 5-sample debounce period gives
  *          ~50 ms of glitch rejection.
  ******************************************************************************
  */
#include "gesture_button.h"
#include "main.h"       /* provides HAL_GPIO_ReadPin, GPIO port/pin defines */

/* ------------------------------------------------------------------------- */
/* Pin assignments (ALIENTEK ATK-DNN647 schematic)                          */
/* ------------------------------------------------------------------------- */
#define BTN_KEY0_PORT  GPIOC
#define BTN_KEY0_PIN   GPIO_PIN_6

#define BTN_KEY1_PORT  GPIOD
#define BTN_KEY1_PIN   GPIO_PIN_1

#define BTN_KEY2_PORT  GPIOG
#define BTN_KEY2_PIN   GPIO_PIN_11

/* ------------------------------------------------------------------------- */
/* Debounce parameters                                                      */
/* ------------------------------------------------------------------------- */

/** Number of consecutive stable samples required to confirm a press.
 *  With polling at ~10 ms, 5 samples ≈ 50 ms debounce time.
 */
#define DEBOUNCE_SAMPLES  5U

/* ------------------------------------------------------------------------- */
/* Per-button state machine                                                  */
/* ------------------------------------------------------------------------- */
typedef enum {
    BTN_IDLE     = 0,  /* waiting for press (or just released) */
    BTN_DEBOUNCE,      /* counting stable low samples */
    BTN_PRESSED,       /* press confirmed, event pending consumption */
    BTN_RELEASE        /* waiting for release back to high */
} btn_state_t;

typedef struct {
    btn_state_t state;
    uint8_t     debounce_cnt;   /* consecutive low samples during DEBOUNCE */
    uint32_t    evt_mask;       /* event bit this button produces */
} btn_t;

/* Three buttons, indexed by the same order as the event bit shifts */
static btn_t s_buttons[3];

/* ------------------------------------------------------------------------- */
/* GPIO tables – keep init and poll loops unified                            */
/* ------------------------------------------------------------------------- */
typedef struct {
    GPIO_TypeDef *port;
    uint16_t      pin;
} btn_gpio_t;

static const btn_gpio_t s_btn_gpio[3] = {
    { BTN_KEY0_PORT, BTN_KEY0_PIN },
    { BTN_KEY1_PORT, BTN_KEY1_PIN },
    { BTN_KEY2_PORT, BTN_KEY2_PIN },
};

static const uint32_t s_btn_evt[3] = {
    GESTURE_BUTTON_EVT_MODE,
    GESTURE_BUTTON_EVT_PHASE,
    GESTURE_BUTTON_EVT_RECORD,
};

/* ------------------------------------------------------------------------- */
/* Public API                                                                */
/* ------------------------------------------------------------------------- */

void gesture_button_init(void)
{
    GPIO_InitTypeDef gpio = {0};

    /* Enable GPIO clocks for ports that may not be already on.
     * GPIOD and GPIOG are enabled by MX_GPIO_Init(); GPIOC is not.
     * Calling these repeatedly is harmless (idempotent in HW).
     */
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();
    __HAL_RCC_GPIOG_CLK_ENABLE();

    gpio.Mode  = GPIO_MODE_INPUT;
    gpio.Pull  = GPIO_PULLUP;   /* active-low: pull-up so released = 1 */
    gpio.Speed = GPIO_SPEED_FREQ_LOW;

    for (int i = 0; i < 3; i++) {
        gpio.Pin = s_btn_gpio[i].pin;
        HAL_GPIO_Init(s_btn_gpio[i].port, &gpio);

        /* init state machine */
        s_buttons[i].state        = BTN_IDLE;
        s_buttons[i].debounce_cnt = 0;
        s_buttons[i].evt_mask     = s_btn_evt[i];
    }
}

int gesture_button_poll(uint32_t *events)
{
    uint32_t evt_bits = 0;

    for (int i = 0; i < 3; i++) {
        GPIO_PinState raw = HAL_GPIO_ReadPin(s_btn_gpio[i].port,
                                             s_btn_gpio[i].pin);
        btn_t *btn = &s_buttons[i];

        switch (btn->state) {

        case BTN_IDLE:
            /* Active-low: pressed level is GPIO_PIN_RESET */
            if (raw == GPIO_PIN_RESET) {
                btn->state        = BTN_DEBOUNCE;
                btn->debounce_cnt = 1;
            }
            break;

        case BTN_DEBOUNCE:
            if (raw == GPIO_PIN_RESET) {
                btn->debounce_cnt++;
                if (btn->debounce_cnt >= DEBOUNCE_SAMPLES) {
                    /* Debounce passed — press confirmed */
                    btn->state = BTN_PRESSED;
                }
            } else {
                /* Glitch / bounce — reset */
                btn->state        = BTN_IDLE;
                btn->debounce_cnt = 0;
            }
            break;

        case BTN_PRESSED:
            /* Report rising edge (transition while in PRESSED → release).
             * Task says "rising edge on press, not release" — actually
             * "report only one event per press-and-release cycle (rising
             * edge on press, not release)".  We latch the event as soon
             * as debounce confirms the press (button went low), then
             * report it on the first poll after that.
             */
            evt_bits |= btn->evt_mask;

            /* Move to release-wait state immediately so the event is
             * reported only once.  We wait for the button to go high.
             */
            btn->state = BTN_RELEASE;
            break;

        case BTN_RELEASE:
            if (raw == GPIO_PIN_SET) {
                /* Fully released — back to idle */
                btn->state        = BTN_IDLE;
                btn->debounce_cnt = 0;
            }
            break;
        }
    }

    if (events != NULL) {
        *events = evt_bits;
    }

    return 0;
}
