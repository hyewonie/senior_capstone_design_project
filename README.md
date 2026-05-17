# Toward Accessible Board Game Interaction: A Computer Vision–Based Multisensory Feedback System

A multimodal accessibility prototype that lets a player with visual impairment play a standard, unmodified game of **Sorry!™** independently alongside their sighted peers, using only off-the-shelf hardware.

Senior Design Capstone Project (EN.520.498/499), Spring 2026
Department of Electrical and Computer Engineering, Johns Hopkins University

Authored by **Joon Cho** and **Hyewon Jung**, under the supervision of Dr. Lucas Buccafusca and Dr. Daniel Mendat.

---

## What it does

A single overhead USB webcam observes the physical Sorry! board. A fine-tuned YOLO26n object detector identifies the four pawn colors, the players' hands, the wristband worn by the visually-impaired player, the card deck, and every face-up card. A SIFT-based homography projects those detections onto a logical 16×16 grid, and a finite-state machine sequences one full turn end-to-end:

1. Waits for the player to engage the board
2. Guides the player's hand to the card deck via haptic proximity feedback
3. Recognizes the drawn card
4. Enumerates legal moves and announces the count
5. Helps the player select a pawn and detects pickup
6. Guides the pawn to the chosen destination
7. Confirms drop-off and announces turn completion

Three non-visual feedback channels deliver this information:

- A **BLE haptic wristband** (nRF52840 + ERM motor) with 8-stage proximity-scaled vibration
- An **Arduino-driven tactile pin grid** raising perimeter solenoids to mirror the live board state
- A **USB speaker** narrating game events through pre-rendered OpenAI text-to-speech clips

---

### Requirements

- macOS (Apple Silicon recommended for the demo configuration) or Raspberry Pi 5
- Python 3.11+
- USB webcam supporting MJPG at 1280×720 / 25 fps
- (Optional) Assembled haptic wristband and tactile grid; system runs in stub-hardware mode without them (as it did for our Design Day demo).

### Setup

```bash
git clone https://github.com/hyewonie/senior_capstone_design_project.git
cd senior_capstone_design_project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download the trained model weights (`best.pt`) from the Releases page of this repository and place them in the project root.

### Generate audio clips (one-time, requires OpenAI API key)

```bash
export OPENAI_API_KEY=sk-...
python generate_tts.py
```

This produces the 31 pre-rendered `.mp3` clips under `tts_audio/`. Existing clips are skipped.

### Run

```bash
python main.py
```

Useful environment overrides (full list in `main.py`):

```bash
SORRY_HEADLESS=1 python main.py              # no debug window (max FPS)
SORRY_CONF_THRESH=0.15 python main.py        # lower YOLO confidence threshold
SORRY_CAMERA_INDEX=1 python main.py          # force a specific camera
SORRY_YOLO_DEVICE=mps python main.py         # force Apple Silicon GPU
```

---

## Repository layout

```
├── main.py                       Entry point: camera loop + debug overlay
├── vision_utils.py               YOLO inference, SIFT homography, vision pipeline
├── temporal_card.py              CardStabilizer (streak-and-blip commit)
├── temporal_pawn.py              ColorPawnStabilizer (slot-matched per color)
├── temporal_points.py            StickyPoint (EMA + hold-through-dropout)
├── game_logic.py                 DemoFSM: 5-phase turn finite-state machine
├── sorry_rules.py                Stateless Sorry! rules engine
├── guide_hand.py                 Haptic engine + 4-sub-phase guidance FSM
├── hardware.py                   HardwareController (assembles device stubs)
├── hardware_devices.py           Tactile grid, wristband, and speaker interfaces
├── ble_wristband.py              BLE GATT driver for the nRF52840 wristband
├── ble_test.py                   Standalone BLE bring-up script
├── openai_tts_speaker.py         Pre-rendered TTS playback (pygame.mixer)
├── tts_phrases.py                Single source of truth for the spoken-line manifest
├── generate_tts.py               Offline TTS clip generator (OpenAI API)
├── camera_utils.py               Webcam auto-detection + MJPG configuration
├── firmware/                     Microcontroller firmware
│   ├── tactile/                  Arduino Nano: shift-register + solenoid driver
│   └── wristband/                nRF52840: BLE peripheral + PWM motor control
├── tests/                        Pytest unit tests
├── sorry_ref_3.jpg               Reference board image (SIFT keypoint source)
└── requirements.txt              Python dependencies
```

Excluded from the repository (see `.gitignore`):

- Trained model checkpoints (`best.pt`, `*.tflite`)
- Generated TTS audio (`tts_audio/`) — can be regenerated via `generate_tts.py`
- Training and validation image sets (`merged_dataset/`, `validation_set/`) — available from the authors on request

---

## What works

- **Computer vision perception layer.** YOLO26n fine-tuned on 25,512 labeled frames, reaching **mAP@0.5 = 0.995** and mAP@0.5–0.95 = 0.951 on the 5,104-image held-out validation set, with per-class AP at or above 0.99 for every pawn color, every card face, and the card deck. SIFT-based board localization, three-stage temporal stabilization (cards, pawns, points), and grid mapping all integrate cleanly.
- **Some Game logic.** Five-phase finite-state machine (`WAIT`, `TURN_START`, `FIND_DECK`, `AFTER_DRAW`, `HAND_GUIDE`) drives a complete user turn including card-draw acceptance, interactive pawn selection, pickup detection, drop-off confirmation, wrong-cell and stall recovery, and end-of-game announcements (both win and loss-by-opponent). Hardened against realistic user errors and YOLO flicker through an occlusion-resistance snapshot mechanism and conservative phase transitions.
- **Audio narration.** Thirty-one pre-rendered OpenAI TTS clips (`alloy` voice) played through a thread-safe FIFO queue with an interrupt path for state-change cues. Works identically across the Pi/Mac platform split.
- **End-to-end demo configuration.** Full perception → game logic → speaker loop runs at the camera-paced **25 FPS on Apple Silicon** with the full-precision PyTorch checkpoint.
- **Wristband firmware (in isolation).** nRF52840-based wristband with ERM vibration motor, controlled over BLE GATT from the host. PWM-modulated 8-stage proximity guidance with hysteresis between stages. Works in standalone bench tests.

---

## What doesn't work

- **Tactile pin grid — half fabricated.** The circuit schematic is finalized, the Arduino firmware is validated on a single 8-solenoid bank, and the housing CAD is complete. **Only half of the 60-cell perimeter solenoid array has been hand-soldered**, so the tactile grid was not part of the Design Day live demonstration.
- **BLE haptic wristband — failed at the demo.** The wristband worked during integration testing in the days before Design Day but did not function during the live demonstration itself. Suspected cause is BLE pairing issue in a large gym, although this is a suspicion only.
- **Raspberry Pi deployment — regressed.** The INT8 QAT-quantized model deployed and benchmarked at approximately 89 ms/frame on the Pi 5 in isolation, but integration with the full game-logic process introduced an accuracy regression (false detections off the board, missing pawns in clear view) that we were unable to root-cause within the integration window. The Design Day demo therefore ran on a Mac with the full-precision PyTorch checkpoint. Most likely root cause is CPU contention between the inference thread and the FSM/audio threads.
- **Full Sorry! ruleset.** The following standard Sorry! mechanics are **not** implemented in the current rules engine:
  - 4-card backward movement (currently treated as advance 4)
  - 7-card split between two pawns
  - 10-card forward-or-backward choice
  - 11-card swap with an opponent's pawn
  - Sorry!-card swap with an opponent in start (currently just fires a wristband cue and resets the turn)
  - Slides (the `SLIDE_DEST` table is precomputed but `legal_destinations()` does not currently apply slide chaining)
  - Multi-player turn enforcement — the system only guides the green (user) player; opponents move their own pawns physically without system guidance

---

## Validation performance

Final model evaluated on the 5,104-image held-out validation set using Ultralytics' `model.val()`:

| Class       | Instances | Precision | Recall | mAP@0.5 | mAP@0.5–0.95 |
|-------------|----------:|----------:|-------:|--------:|-------------:|
| **all**     | 99,355    | 0.990     | 0.987  | 0.994   | 0.944        |
| card_deck   | 5,104     | 0.996     | 1.000  | 0.995   | 0.970        |
| card_1–12   | various   | ≥ 0.985   | ≥ 0.956| ≥ 0.974 | ≥ 0.960      |
| card_sorry  | 750       | 0.956     | 0.997  | 0.994   | 0.974        |
| red_pawn    | 20,416    | 0.997     | 0.980  | 0.995   | 0.946        |
| green_pawn  | 20,396    | 0.994     | 0.971  | 0.994   | 0.941        |
| yellow_pawn | 20,408    | 0.997     | 0.980  | 0.995   | 0.953        |
| blue_pawn   | 20,414    | 0.995     | 0.965  | 0.994   | 0.937        |
| player_hand | 5,115     | 0.986     | 0.976  | 0.993   | 0.744        |
| wristband   | 582       | 0.986     | 0.982  | 0.994   | 0.767        |

End-to-end frame rate: **25 FPS** on Apple Silicon (camera-paced), ~8–10 FPS on Raspberry Pi 5 (inference-bound).

---

## Acknowledgements

Technical mentorship by **Prof. Lucas Buccafusca** and **Prof. Daniel Mendat**. Business mentorship by **Prof. Lawrence Aronhime** and **Abhiram Sasidharan**.

Special thanks to the JHU first-year ECE students who assisted with the CVAT data annotation campaign: Aayushi Agarwal, Diana Arizmendi, Mika Azim, Rohan Jay, Jason A. Konadu, Katie Martin, Daniel Min, Fanxiu Sophie Qiu, Eli Tabak, Diana Alcota Varas, and Victor Zhou.

---

## Documents

- Final Engineering Design Report (PDF) — available on request from the authors
- Design Day Poster — available on request from the authors
- CVAT Annotation Guide (used to train the student annotators) — available on request from the authors

---

## Authors

- **Joon Cho** — hardware design, firmware, electronics integration
- **Hyewon Jung** — perception, software, system integration

Johns Hopkins University, Department of Electrical and Computer Engineering, Spring 2026.
