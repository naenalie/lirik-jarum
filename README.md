# Lirik Jarum

[![tests](https://github.com/naenalie/lirik-jarum/actions/workflows/ci.yml/badge.svg)](https://github.com/naenalie/lirik-jarum/actions/workflows/ci.yml)

**Live:** https://naenalie.github.io/lirik-jarum/ (interface in Bahasa Indonesia)

A phone camera watches the needle of an ordinary manual (aneroid) blood pressure gauge while the cuff is let down. Every heartbeat makes the needle wiggle by 1 to 4 mmHg. Lirik Jarum reads the needle from the video, pulls those wiggles out of the falling cuff pressure, builds the oscillometric envelope, and a small neural network estimates systolic and diastolic pressure from it: what a digital monitor does with its pressure sensor, done here with the camera and the dial the nurse already has.

Everything runs in the browser. No video or number leaves the device. No library, no API key.

> **Not a medical device.** This is a learning tool (Kecerdasan Buatan course project). The network was trained and tested only on simulated patients. Do not use it for treatment decisions.

![screenshot](docs/screenshot.png)

## Who it is for

Nurses, midwives, posyandu cadres and health students who measure blood pressure by hand with an aneroid gauge and a stethoscope. It gives them a second opinion from the same cuff, checks the deflation speed (guidelines ask for 2 to 3 mmHg per second), and lets them compare what they heard with what the needle showed.

## How to use it

1. **Coba pasien simulasi**: a simulated patient is inflated and deflated on a drawn gauge; the reader works on the rendered pixels, and the true values are shown next to the estimates.
2. **Pakai kamera** or **Unggah video**: put the phone on a stand facing the dial, tap the needle pivot, the 0 mark and the 300 mark once (calibration), press *Mulai rekam*, inflate, then deflate slowly.

## Research notes

### Background

Manual aneroid gauges are still the everyday tool in many clinics and community health posts in Indonesia. Reading them well depends on the listener: deflating too fast, rounding to 0 or 5 (terminal digit preference) and missing the first Korotkoff sound are common errors. Automatic oscillometric monitors avoid the listener, but they are another device to buy, calibrate and keep powered. The needle of a manual gauge already shows the oscillations an automatic monitor uses: it shakes a little with every beat. Nobody reads that shake, because it is too small and fast for the eye.

### What already exists, and how this differs

I searched on 13 Dec 2026 in English, Indonesian, Chinese and Japanese: web search, Google-indexed journals and PubMed Central, Indonesian campus repositories (UGM, UB JTIIK, UNEJ, UNDIP, UKWMS), patents (Google Patents, USPTO), GitHub (all 27 repositories matching "sphygmomanometer" and several gauge/camera queries), Hackaday/Hackster, Reddit and YouTube.

| Work | What it does | Difference |
|---|---|---|
| Smartphone BP by finger pressing (Chandrasekhar et al., Sci. Transl. Med. 2018), transdermal optical imaging (Luo et al., Circ. Cardiovasc. Imaging 2019), UCSD clip-on (2023) | Cuffless estimation from skin/PPG signals | Measure the body, not a cuff; no gauge involved |
| Analog gauge reading with computer vision (Roboflow; "Under pressure", arXiv 2404.08785; SciTePress 2019; Chinese patents CN111797909A, CN109117720A) | Read the value of industrial dials from images | Read a static value; none extracts the beat-by-beat oscillation or does oscillometry |
| Reading digital BP monitor displays (ESP32-CAM project on Hackster; Omron digit OCR on GitHub) | OCR of the 7-segment result | The monitor already did the measuring |
| Arduino oscillometric monitors (e.g. MPX5500DP + Android, JTIIK UB; MPX5050GP, UKWMS) | Electronic pressure sensor in the cuff line | Needs added hardware |
| US8016765B2 (manual and electronic sphygmomanometer in one enclosure) | Pressure transducer next to the dial | Hardware, not a camera |
| Pachon oscillometer (1909) | A dedicated dial that shows oscillation amplitude, read by eye | Historical precedent for "oscillations on a dial"; separate instrument, no automatic estimate |

I found nothing that uses a camera on an ordinary manual gauge to recover the oscillometric signal from the needle and estimate systolic and diastolic pressure.

### Contribution

1. **Needle reader** robust to printed numbers and ticks: radial ray scan from the calibrated pivot, scored by the mean of each ray's least-dark samples (a needle is dark along the whole ray, numerals only on part of it), sub-step parabolic peak, confidence as a robust z-score, and tracking.
2. **Camera oscillometry**: separating the beat wiggle from the deflation ramp with a local linear trend, autocorrelation-guided beat detection (so needle ringing is not counted as beats), kernel-smoothed envelope over cuff pressure, MAP near its peak (the peak drifts above true MAP for stiff arteries, which is also why a fixed ratio misses).
3. **Learned envelope reader**: an MLP (28 inputs: 25 normalised envelope samples around MAP + MAP, heart rate, deflation rate; tanh 24 and 12; 2 outputs) trained on simulated patients whose artery stiffness changes the envelope shape, compared with the best fixed-ratio rule fitted on the same data. The network can be retrained in the visitor's browser.
4. **Practice feedback**: deflation rate per second and per beat against the 2 to 3 mmHg/s guideline, comparison with the stethoscope reading, and a note on rounding to 0 or 5.

### Method

- `src/sim.js`: brachial pulse shape; arterial volume vs transmural pressure as an asymmetric sigmoid (collapse width c1, distension width c2: larger c2 = stiffer artery); cuff deflation with an Ornstein-Uhlenbeck valve wobble; needle as a damped second-order system (≈9 Hz, ζ 0.55) with tremor.
- `src/gauge.js`: software renderer of a 0-300 mmHg dial (ticks, numerals, glare, sensor noise, slow shake), so the same pixels are tested in node and shown in the page.
- `src/vision.js`: calibration from three taps and the needle reader.
- `src/osc.js`: trend, beats, envelope, fixed-ratio method, features.
- `src/nn.js`: MLP with Adam written by hand. `test/train.mjs` writes `model/net.json`.

### Evaluation (simulation only)

800 held-out simulated patients (systolic 95-190, pulse pressure 28-90, heart rate 52-115, deflation 1.6-5.5 mmHg/s), envelope from the needle trace with 0.1-0.4 mmHg reading noise:

| | Systolic MAE | Diastolic MAE | Systolic within ±5 mmHg |
|---|---|---|---|
| Neural network | 2.45 mmHg | 1.09 mmHg | 89.6% |
| Best fixed ratio (0.50 / 0.60) | 5.82 mmHg | 2.33 mmHg | 48.4% |

Whole chain from pixels (`test/eval-video.mjs`: 20 simulated patients, 27,823 rendered frames with sensor noise σ 9, sub-pixel shake, calibration taps 1 to 2 px off): needle reading error −1.06 ± 0.42 mmHg (the constant part comes from the off-centre taps and cancels out in the oscillations); neural network systolic MAE 1.76 mmHg, diastolic MAE 1.07 mmHg.

These numbers say the method is consistent with its own physiological model. They say nothing yet about real patients. The next step would be paired recordings: a phone on the gauge and a validated automatic monitor (or two trained observers) on the same arm, following the AAMI/ESH/ISO 81060-2 protocol.

### Limits

- Trained on simulation; real arteries, cuffs and gauges differ.
- The phone must be still and roughly square to the dial; the reader assumes a circular dial (no perspective correction).
- 30 fps cameras are enough for the beat wiggle; strong motion blur or a glare spot on the needle lowers confidence.
- Irregular rhythms (atrial fibrillation) are not modelled.

## Architecture

```mermaid
flowchart LR
  A[Camera / video / simulator] --> B[Frame grab<br/>canvas ImageData]
  B --> C[Needle reader<br/>radial ray scan from pivot,<br/>robust peak + tracking]
  C --> D[Pressure trace<br/>mmHg vs time]
  D --> E[Trend + wiggle split<br/>local linear fit]
  E --> F[Beat detection<br/>autocorrelation period]
  F --> G[Oscillometric envelope<br/>kernel smoothing on 1 mmHg grid]
  G --> H[Features<br/>25 envelope samples + MAP, HR, rate]
  H --> I[MLP 28-24-12-2<br/>systolic, diastolic]
  G --> J[Fixed-ratio baseline]
  I --> K[Results, deflation-rate check,<br/>stethoscope comparison]
  J --> K
  S[Patient simulator<br/>arterial compliance, valve, needle dynamics] -.training data.-> I
```

| Module | What it does |
| --- | --- |
| `src/vision.js` | 3-tap calibration, needle angle from pixels, confidence |
| `src/osc.js` | trend/wiggle split, beat detection, envelope, fixed-ratio baseline, features; refuses traces with no pulse |
| `src/nn.js` | small MLP with Adam, JSON export, in-browser retraining |
| `src/sim.js` | simulated patients with varying artery stiffness, deflation rate and tremor |
| `src/gauge.js` | software-rendered dial, so the same pixels are tested in Node and in the browser |
| `test/` | unit and regression tests, training script, end-to-end pixel evaluation |

## Engineering

- No dependencies and no build step. The browser loads the ES modules directly; Node runs the same files for tests and training.
- `npm test` runs 7 tests: calibration, needle reading on noisy shaken frames, heart-rate and MAP detection, refusal on traces with no pulse, network training and serialisation, and a regression check that the shipped model still beats the fixed-ratio baseline.
- GitHub Actions runs the tests and a 5-patient end-to-end pixel evaluation on every push.
- The tests caught one real bug during development: a cuff trace with no pulse used to produce a confident but meaningless result. The analysis now refuses it.

## Run locally

```
python3 -m http.server   # then open http://localhost:8000
npm test                        # unit and regression tests
node test/train.mjs 5000 200   # retrain the bundled model
node test/eval-video.mjs 20     # end-to-end check from rendered pixels
```

## License

MIT
