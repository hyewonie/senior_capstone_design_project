/*
 * Envisioning Play — perimeter tactile grid (Arduino Nano)
 *
 * Receives 31-bit packed frames over USB serial from the Mac and drives
 * a chain of 4× 74HC595 shift registers → 4× ULN2803A → 31 solenoids
 * arranged around the outer board perimeter (left edge + top edge,
 * sharing one corner). Bit 31 of bank 3 is unused/fake and always
 * masked to 0.
 *
 * Frame format (10 bytes total, little-endian byte order):
 *
 *   [0xAA] [active byte 0..3] [pulse byte 0..3] [0x55]
 *
 *     active mask: every pin that should currently be visible
 *     pulse  mask: subset of active that should blink/pulse locally
 *
 * The Mac sends a frame whenever the board state changes; this sketch
 * runs the local on/off pulse timing for the pulsing pins, so latency
 * over USB doesn't jitter the blink.
 */

// 74HC595 pins
const int dataPin  = 8;   // SER  / DS
const int clockPin = 9;   // SRCLK / SHCP
const int latchPin = 10;  // RCLK  / STCP

const int NUM_SHIFT_REGS = 4;
const int NUM_BYTES = 4;
const int NUM_PINS  = 31;

// Frame format
const byte START_BYTE = 0xAA;
const byte END_BYTE   = 0x55;

// Mask fake/unused outputs. Bank 3 has only 7 real solenoids
// (top edge cells 24..30); bit 7 of bank 3 is fake.
const byte VALID_MASKS[NUM_BYTES] = {
  0b11111111,  // bank 0: pins 0..7   (left edge upper half)
  0b11111111,  // bank 1: pins 8..15  (left edge lower half)
  0b11111111,  // bank 2: pins 16..23 (top edge cells 1..8)
  0b01111111   // bank 3: pins 24..30 (top edge cells 9..15) + 1 unused
};

byte activeState[NUM_BYTES]  = {0};
byte pulseState[NUM_BYTES]   = {0};
byte displayState[NUM_BYTES] = {0};

// Serial receive state
bool receivingFrame = false;
int  byteIndex      = 0;

// Pulse timing (Arduino renders the pulse locally so BLE latency over
// the host link doesn't show up as jitter).
bool          pulsePhaseOn    = true;
unsigned long lastPulseToggle = 0;
const unsigned long pulseOnMs  = 400;
const unsigned long pulseOffMs = 300;

// ---------------------------------------------------------------
// Apply the valid-output masks so fake bits never reach a solenoid.
// Also enforce pulse ⊆ active so a pulsing pin is at least active.
// ---------------------------------------------------------------
void applyMasks() {
  for (int i = 0; i < NUM_BYTES; i++) {
    activeState[i] &= VALID_MASKS[i];
    pulseState[i]  &= VALID_MASKS[i];
    pulseState[i]  &= activeState[i];
  }
}

// ---------------------------------------------------------------
// Push the current displayState to the 74HC595 chain.
// ---------------------------------------------------------------
void shiftOutDisplayState() {
  digitalWrite(latchPin, LOW);
  // Send farthest register first. If the physical wire order is
  // reversed, swap MSBFIRST/LSBFIRST or the loop direction.
  for (int i = NUM_BYTES - 1; i >= 0; i--) {
    shiftOut(dataPin, clockPin, MSBFIRST, displayState[i]);
  }
  digitalWrite(latchPin, HIGH);
}

// ---------------------------------------------------------------
// Compute what should currently be visible (active minus the pulsing
// pins during the OFF phase) and push it out.
// ---------------------------------------------------------------
void recomputeDisplayState() {
  applyMasks();
  for (int i = 0; i < NUM_BYTES; i++) {
    if (pulsePhaseOn) {
      displayState[i] = activeState[i];
    } else {
      // During the OFF phase, hide only the pulsing pins; static pins
      // stay raised.
      displayState[i] = activeState[i] & ~pulseState[i];
    }
    displayState[i] &= VALID_MASKS[i];
  }
  shiftOutDisplayState();
}

void clearAll() {
  for (int i = 0; i < NUM_BYTES; i++) {
    activeState[i]  = 0;
    pulseState[i]   = 0;
    displayState[i] = 0;
  }
  shiftOutDisplayState();
}

void setup() {
  pinMode(dataPin,  OUTPUT);
  pinMode(clockPin, OUTPUT);
  pinMode(latchPin, OUTPUT);
  clearAll();
  Serial.begin(115200);
  delay(1000);
  Serial.println("31-bit tactile grid receiver ready.");
}

void loop() {
  // ---------- Serial frame parser ----------
  while (Serial.available() > 0) {
    byte incoming = Serial.read();

    if (!receivingFrame) {
      if (incoming == START_BYTE) {
        receivingFrame = true;
        byteIndex      = 0;
      }
      continue;
    }

    if (byteIndex < NUM_BYTES) {
      activeState[byteIndex] = incoming;
      byteIndex++;
      continue;
    }

    if (byteIndex < 2 * NUM_BYTES) {
      pulseState[byteIndex - NUM_BYTES] = incoming;
      byteIndex++;
      continue;
    }

    if (byteIndex == 2 * NUM_BYTES) {
      if (incoming == END_BYTE) {
        recomputeDisplayState();
        Serial.println("Frame received.");
      } else {
        Serial.println("Frame error: bad end byte");
      }
      receivingFrame = false;
      byteIndex      = 0;
    }
  }

  // ---------- Local pulse timing ----------
  unsigned long now      = millis();
  unsigned long interval = pulsePhaseOn ? pulseOnMs : pulseOffMs;
  if (now - lastPulseToggle >= interval) {
    pulsePhaseOn    = !pulsePhaseOn;
    lastPulseToggle = now;
    recomputeDisplayState();
  }
}
