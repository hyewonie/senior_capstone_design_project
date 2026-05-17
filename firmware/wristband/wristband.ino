/*
 * Envisioning Play — wristband firmware
 *
 * Hardware: Seeed Studio XIAO nRF52840 Sense + ERM motor.
 * Library:  Adafruit Bluefruit nRF52 (install via Arduino Boards Manager
 *           "Adafruit nRF52 by Adafruit").
 *
 * What this sketch does
 * ---------------------
 *   1. Advertises as "Wristband" so the Mac-side bleak driver can find it.
 *   2. Exposes one custom GATT service with one writable characteristic.
 *      The characteristic accepts a single uint8 byte representing a
 *      haptic *stage*:
 *          0    = motor off
 *          1..7 = pulsed haptic stages, sparse → dense
 *          8    = constant on (player has hit their target)
 *      Bytes ≥ 9 from the host are clamped to 8 (treated as continuous).
 *   3. Renders the pulse pattern *here* on the XIAO. The Python side just
 *      writes a stage byte; BLE write latency doesn't jitter the pulse.
 *   4. On disconnect, the motor is forced off and the board re-enters
 *      advertising mode, ready for the next session.
 *   5. Safety net: if no stage byte arrives within MOTOR_TIMEOUT_MS,
 *      the motor is forced to 0 — covers BLE stalls without crashing.
 *
 * Stage timing (per-stage on/off durations + per-stage intensity)
 * ---------------------------------------------------------------
 *   Each stage has its own ON duration (ms), OFF duration (ms), and PWM
 *   intensity (0..MAX_PWM). Lower stages are weaker AND slower; higher
 *   stages are stronger AND faster. Stage 8 is special-cased to a
 *   constant on at the highest intensity (no pulsing).
 *
 *       stage 1: 60  PWM, 120 ms ON / 900 ms OFF   (sparse, far away)
 *       stage 2: 60  PWM, 140 ms ON / 700 ms OFF
 *       stage 3: 80  PWM, 160 ms ON / 500 ms OFF
 *       stage 4: 80  PWM, 180 ms ON / 350 ms OFF
 *       stage 5: 100 PWM, 220 ms ON / 220 ms OFF
 *       stage 6: 120 PWM, 220 ms ON / 220 ms OFF
 *       stage 7: 145 PWM, 220 ms ON / 220 ms OFF
 *       stage 8: 170 PWM, constant on              (you're on the target)
 *
 *   All PWM values pass through ``MAX_PWM`` clamping in setMotorPWM, so
 *   the motor never sees more than 170. This protects the ERM driver
 *   on the perfboard from thermal/over-current stress.
 *
 * Wiring (the user's perfboard already has this — adjust MOTOR_PIN below if
 * the wired GPIO is different)
 * ----------------------------------------------------------------------
 *   XIAO D1  ──[1k]── MOSFET gate
 *   XIAO 3V3 (or VBAT) ── motor (+) ── motor (-) ── MOSFET drain
 *   MOSFET source ── GND
 *   Flyback diode across the motor recommended.
 */

#include <bluefruit.h>

// ===================================================================
// Configuration
// ===================================================================

#define MOTOR_PIN          D1
#define ADVERTISED_NAME    "Wristband"   // bleak scans for "Wrist*"

// Safety
#define MOTOR_TIMEOUT_MS   3000UL        // force motor off if host stops talking
#define MAX_PWM            180           // clamp every PWM write — protects driver

// Custom GATT UUIDs (must match ble_wristband.py exactly).
//
//   Service:        12345678-1234-5678-1234-56789abcdef0
//   Characteristic: abcdef01-1234-5678-1234-56789abcdef0
//
// Bluefruit takes 128-bit UUIDs as a *little-endian* byte array, so the
// human-readable form is reversed. Don't edit these unless you also edit
// the Python constants.
const uint8_t SERVICE_UUID[16] = {
    0xf0, 0xde, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x12,
    0x78, 0x56, 0x34, 0x12, 0x78, 0x56, 0x34, 0x12
};
const uint8_t CHAR_UUID[16] = {
    0xf0, 0xde, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x12,
    0x78, 0x56, 0x34, 0x12, 0x01, 0xef, 0xcd, 0xab
};

// ===================================================================
// Stage tables — per-stage PWM intensity + ON/OFF durations
// Index 0 is unused so stage number maps directly into the array.
// ===================================================================

const int           NUM_STAGES = 8;

const int           STAGE_PWM[NUM_STAGES + 1] = {
    0,      // 0 — off
    60,     // 1
    60,     // 2
    80,     // 3
    80,     // 4
    100,    // 5
    120,    // 6
    145,    // 7
    170,    // 8 — constant on
};

const unsigned long STAGE_ON_MS[NUM_STAGES + 1] = {
    0,
    120, 140, 160, 180,        // 1..4
    220, 220, 220,             // 5..7
    0,                         // 8 — constant on, ignored
};

const unsigned long STAGE_OFF_MS[NUM_STAGES + 1] = {
    0,
    900, 700, 500, 350,        // 1..4
    220, 220, 220,             // 5..7
    0,                         // 8 — constant on, ignored
};

// ===================================================================
// State
// ===================================================================

BLEService           hapticService(SERVICE_UUID);
BLECharacteristic    hapticChar(CHAR_UUID);

volatile uint8_t     gStage         = 0;
volatile bool        gStageChanged  = true;
volatile unsigned long gLastCommandMs = 0;

bool                 gMotorPulseOn  = false;
unsigned long        gLastPulseChange = 0;

// ===================================================================
// Helpers
// ===================================================================

void setMotorPWM(int pwm)
{
    pwm = constrain(pwm, 0, MAX_PWM);
    analogWrite(MOTOR_PIN, pwm);
}

// ===================================================================
// BLE callbacks
// ===================================================================

void onWrite(uint16_t conn_handle, BLECharacteristic* chr,
             uint8_t* data, uint16_t len)
{
    (void)conn_handle;
    (void)chr;
    if (len < 1) return;
    int b = data[0];
    if (b < 0)            b = 0;
    if (b > NUM_STAGES)   b = NUM_STAGES;   // clamps the host's "9 = continuous" → 8

    gLastCommandMs = millis();              // refresh watchdog on every write
    if ((uint8_t)b != gStage) {
        gStage         = (uint8_t)b;
        gStageChanged  = true;
        Serial.print("[wristband] stage = ");
        Serial.println(b);
    }
}

void onConnect(uint16_t conn_handle)
{
    (void)conn_handle;
    gLastCommandMs = millis();              // grace period after connect
    Serial.println("[wristband] connected");
}

void onDisconnect(uint16_t conn_handle, uint8_t reason)
{
    (void)conn_handle;
    Serial.print("[wristband] disconnected, reason 0x");
    Serial.println(reason, HEX);

    // Belt-and-suspenders: zero the motor on link loss in addition to
    // the 3 s timeout watchdog.
    gStage         = 0;
    gStageChanged  = true;
    setMotorPWM(0);

    Bluefruit.Advertising.start(0);
}

// ===================================================================
// BLE setup
// ===================================================================

void startAdvertising()
{
    Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
    Bluefruit.Advertising.addTxPower();
    Bluefruit.Advertising.addService(hapticService);
    Bluefruit.ScanResponse.addName();
    Bluefruit.Advertising.restartOnDisconnect(true);
    Bluefruit.Advertising.setInterval(32, 244);   // 20 ms / 152 ms
    Bluefruit.Advertising.setFastTimeout(30);
    Bluefruit.Advertising.start(0);               // 0 = forever
    Serial.println("[wristband] advertising as \"" ADVERTISED_NAME "\"");
}

void setup()
{
    Serial.begin(115200);

    pinMode(MOTOR_PIN, OUTPUT);
    setMotorPWM(0);

    Bluefruit.begin();
    Bluefruit.setName(ADVERTISED_NAME);
    Bluefruit.setTxPower(4);
    Bluefruit.Periph.setConnectCallback(onConnect);
    Bluefruit.Periph.setDisconnectCallback(onDisconnect);

    hapticService.begin();

    hapticChar.setProperties(CHR_PROPS_WRITE_WO_RESP | CHR_PROPS_WRITE);
    hapticChar.setPermission(SECMODE_OPEN, SECMODE_OPEN);
    hapticChar.setFixedLen(1);
    hapticChar.setWriteCallback(onWrite);
    hapticChar.begin();

    startAdvertising();
}

// ===================================================================
// Pulse renderer — runs every loop iteration
// ===================================================================

void loop()
{
    unsigned long now = millis();

    // Watchdog: if the host stops talking for too long, fail safe.
    if ((now - gLastCommandMs) > MOTOR_TIMEOUT_MS) {
        gStage = 0;
    }

    uint8_t stage = gStage;

    // Stage transition: snap into the right output state immediately so
    // the first pulse of the new stage doesn't have to wait out the
    // previous stage's OFF duration (e.g. 900 ms on stage 1).
    if (gStageChanged) {
        gStageChanged    = false;
        gLastPulseChange = now;
        if (stage == 0) {
            gMotorPulseOn = false;
            setMotorPWM(0);
        } else if (stage == NUM_STAGES) {
            gMotorPulseOn = true;
            setMotorPWM(STAGE_PWM[NUM_STAGES]);
        } else {
            gMotorPulseOn = true;
            setMotorPWM(STAGE_PWM[stage]);
        }
    }

    if (stage == 0) {
        setMotorPWM(0);
        gMotorPulseOn = false;
    } else if (stage == NUM_STAGES) {
        // Stage 8 — constant on at MAX_PWM intensity.
        setMotorPWM(STAGE_PWM[NUM_STAGES]);
        gMotorPulseOn = true;
    } else {
        // Stages 1..7 — alternate ON / OFF using per-stage durations.
        unsigned long interval = gMotorPulseOn
            ? STAGE_ON_MS[stage]
            : STAGE_OFF_MS[stage];

        if ((now - gLastPulseChange) >= interval) {
            gLastPulseChange = now;
            gMotorPulseOn    = !gMotorPulseOn;
            setMotorPWM(gMotorPulseOn ? STAGE_PWM[stage] : 0);
        }
    }

    // 5 ms tick is plenty for haptic granularity and saves battery vs.
    // a tight busy loop. Bluefruit runs on its own task so this delay
    // doesn't stall BLE.
    delay(5);
}
