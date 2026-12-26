# Control-room operator monitoring

Watches a camera, a webcam, or an uploaded video or photo, and raises an alert when the operator's seat is empty, someone uses a
phone, someone looks tired, someone has fallen, or a restricted door opens. Every alert is stored
with a snapshot and a 10-second clip and appears live on a dashboard, with a pop-up and a sound.

All inference runs locally on the CPU. No cloud AI service is used.

**Results in short** (12 test clips, 8.4 minutes): falls 3 of 3, door entries 2 of 2, empty seat 1 of 2,
phone use 2 of 3, fatigue 0 of 2, and no false alarms. Speed is about 12 analysed frames per second for one
720p stream on a laptop CPU. [Evaluation](#evaluation) explains every miss.

## Run it

You need Docker with Compose.

```bash
cp .env.example .env          # then change the passwords and SECRET_KEY
docker compose up --build     # the first build downloads about 4 GB and takes several minutes
docker compose port api 8000  # shows the address, for example 0.0.0.0:52839
```

Open `http://localhost:<port>` and sign in with `ADMIN_EMAIL` and `ADMIN_PASSWORD` from `.env`. No host port is
fixed, so Docker picks a free one. The API documentation is at `/docs` and the health check at `/api/health`.

The dashboard offers three ways to start:

- **Use my webcam:** the browser sends its picture to the server. Browsers allow this only on `localhost` or https.
- **Upload a photo or video:** or drop the file anywhere on the page. A photo is checked as if the scene stayed exactly
  like that for 30 seconds, so the normal time rules apply. The result takes about 15 seconds.
- **Connect a camera:** with its RTSP address.

On a running camera or webcam you can also:

- **Mark the restricted door:** drag a box closely around it while it is closed and nobody is in front of it. The alert comes when the
  door opens, not when someone walks past or stands in front of it.
- **Mark the seat area** in the same way, or use the whole picture. With an area, only people in it count as being there.
- **Switch the "Workstation is empty" alert on or off** for this camera. It is raised only when nobody at all has been
  there for 20 s; one person is enough to prevent it. The dashboard shows the total number of people in view.

These settings are kept for the next time the same camera or webcam starts, and they replace the areas in its YAML file.

Five cards, one per alert type and named like the alert, show the check live with its level, rule and number of alerts, for example "Phone in use: alert in 6 s". A new alert opens a pop-up and plays a sound.
The sound repeats every 10 s only while the problem is still happening, until someone acknowledges or hides the alert.
Once it is over the sound stops, the pop-up closes and the page turns green without anyone acknowledging it; the alert
stays in the list as open. A new alert of the same type on the same camera within 30 s does not start a new sound at once.

### Simulated camera

```bash
docker compose --profile rtsp up --build
```

This also starts MediaMTX and an ffmpeg loop. Choose **Connect a camera** with the address `rtsp://mediamtx:8554/cam1` and
the room settings "Sample room". An empty-seat alert appears after about a minute. To loop your own video, put it in
`data/clips` and set `RTSP_FILE` in `.env`.

### Without Docker

Python 3.11, Node 24 and ffmpeg are needed.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_models.py
cd web && npm ci && npm run build && cd ..
uvicorn app.api:app --port 8000      # needs the variables in .env
python -m app.worker                 # in a second terminal
```

Without `DATABASE_URL` it uses a local SQLite file. Docker always uses PostgreSQL.

## Architecture

```text
 upload, webcam ─┐      ┌──────────────── worker (one process per source) ─────────────────┐
                 ├────► │ decode ► detect people ► track ► phone, face, posture ► rules    │
 RTSP camera ────┘      │   └► rolling buffer ───────────────────────► snapshot + clip     │
                        └───────┬──────────────────────┬───────────────────────┬───────────┘
                          events│          latest frame│                 images│and clips
                                ▼                      ▼                       ▼
                           PostgreSQL            └───────── volume "evidence" ─┘
                                │                               │
                                └──────────► FastAPI ◄──────────┘
                                                │  REST, SSE (events), MJPEG (live video)
                                                ▼
                                   Dashboard (Next.js + TypeScript)
```

| Folder | Contents |
|---|---|
| `app/worker.py` | Reads the sources, runs the pipeline, saves events and evidence |
| `app/pipeline.py`, `app/vision/` | Models, tracking, posture and fatigue score |
| `app/rules.py` | Turns observations into events. Plain Python with no vision libraries, so it is easy to test |
| `app/api.py`, `app/auth.py` | API; sign-in is in one module |
| `web/` | Dashboard, built to static files and served by the API |
| `config/` | One YAML file per camera |
| `eval/`, `training/`, `scripts/`, `tests/` | Evaluation, fine-tuning, downloads and tools, unit tests |

The worker runs separately from the API, so slow video processing never blocks the dashboard. For RTSP it keeps
only the newest frame, so delay cannot build up. If a camera drops out, the dashboard shows a warning and the
worker reconnects.

## Events

The levels are L1 Warning, L2 Supervisory alert, L3 Critical and L4 Emergency.

| Event | Raised when | Level |
|---|---|---|
| `no_operator` | Nobody at all in the workstation area for 20 s. The area is the whole picture unless one is set | L3, then L4 if nobody acknowledges it within 2 min, even if the operator is back |
| `phone_use` | A phone is near a person's hand or face for 10 s. It may be hidden for up to 5 s at a time, but must be seen in at least half of the checks of the last 10 s, and in at least 4 | L1 |
| `fatigue` | The fatigue score is 60 or more for 10 s | L2, then L3 after 60 s |
| `fall` | A person is lying or slumped and does not move for 10 s | L4 |
| `door_entry` (bonus) | The marked door opens during restricted hours. With `trigger: person` in the YAML file, as in the sample rooms: anyone stands in the marked area | L3 |

- **One incident gives one event.** A short grace time covers flicker, and an incident continues if the tracker
  gives the same person a new number.
- **Stored fields:** id, type, level, camera, track id, confidence, start and end time, status
  (open, acknowledged, resolved), snapshot and clip.
- **The clip** covers 5 s before and 5 s after the *alert*, taken from a rolling buffer. A fall alert comes 10 s
  after the fall, so the clip shows the person lying still, not the fall itself. If the camera drops out just after an
  alert, the clip ends there.
- **Face blur:** set `privacy.blur_faces: true` to blur faces in the live view, snapshots and clips. It can miss a
  face for 1–2 s during a fast fall, and it does not change the uploaded video itself.

### Add a camera

Copy `config/sample_room.yaml` to a new name, change the zones, and select that name when adding the camera. A file
only needs the values that differ from `config/default.yaml`. Zones are polygons in 0–1 coordinates, so they work at
any resolution. No code changes are needed, but in Docker rebuild with `docker compose up --build`.

In the dashboard this file appears under "Room settings".

## Models

| Task | Model | Why |
|---|---|---|
| People and body points | YOLO11n-pose | One small model gives both person boxes and the joints needed for posture and hands |
| Person who vanished | YOLO11s-pose | The small model lost 2 of 4 people lying on the floor in development clips. The larger one runs only when someone disappears mid-picture |
| Phone | YOLO11s | Searches a crop around one person at a time, which makes a small phone several times larger for the model |
| Phone held away from the body | YOLO11s, fine-tuned | Searches a wider area for a phone on an outstretched arm or a selfie stick. It gets every third check, and only while the first model finds no phone in use |
| Small phone in the hand | The same fine-tuned model | If the person search finds nothing, looks closely at each hand held above the hips, for people at least 40% as tall as the picture. The phone is shown as a box around the hand |
| Face | MediaPipe FaceLandmarker | Eye, mouth and head-angle measurements on a CPU, without training |
| Tracking | ByteTrack | Fast, and keeps weak detections when someone is partly hidden |

All YOLO models are exported to ONNX and run with ONNX Runtime.

**Fatigue score (0–100):** eye closure over the last 30 s (PERCLOS, up to 70 points), yawns (20) and head nods (25),
capped at 100. An eye counts as closed only when two separate measures agree, because either one alone also fired on
people laughing. Eye closure is ignored while the person is looking at a phone.

**Speed against accuracy:** 12 frames per second are analysed and the rest skipped. The phone model runs on every
fourth analysed frame, or every half second if the computer analyses fewer frames. Running it on every frame would cost about 100 ms per frame, which no longer reaches 10 fps.
Every third frame gave the same test scores but only 9.2 fps.

## Test data and labelling

There are 12 clips of 32–58 s. They are in `data/clips`, with the labels in `labels.csv`.
`python scripts/build_test_set.py` recreates them. None of the source clips was used while the rules were
being developed. One rule was corrected after the first test run; see [Evaluation](#evaluation).

| Clip | Tests |
|---|---|
| t01 | Person leaves the seat, stands at the door, returns |
| t02, t03 | Falls from a chair; in t03 the person ends up partly out of view |
| t04 | Slumps on a bed, dim grey noisy picture |
| t05, t06 | Phone call far from the camera; phones close to the camera, with writing and eating in between |
| t07, t08 | Repeated yawning; the same in the dark |
| t09, t10 | Reading and drinking; nodding, laughing and talking (no alert expected) |
| t11, t12 | Person partly hidden by a screen; one of two people leaves (no alert expected) |

Sources, both of which allow reuse:

- **GMDCSA24** (`Voxel51/GMNCSA24-FO` on Hugging Face, MIT): real recordings of people in a room.
- **`linoyts/wan_*`** (Hugging Face, Apache 2.0): AI-generated videos, used for close-up phones, yawning and nodding.

**Limits of this test set.** It is small: 12 incidents, so one incident changes a score a lot. Nothing was filmed in
a real control room, and the author recorded none of the clips. The source clips last 4–17 s, so scenes were joined, and some parts are played forwards and
backwards to last long enough. The night clips are darkened daytime clips, the screen in t11 is drawn on, and t12
places two recordings side by side. No clip contains a TV remote or a desk handset.

**How it was labelled.** Start and end times were read from frame sheets with visible timestamps, before the system
was run on the clips. A label starts when the behaviour begins, not when the alert is due.

## Evaluation

```bash
python eval/run_eval.py          # about 9 minutes; needs the setup under "Without Docker"
```

A detection counts as correct if it overlaps a label of the same type within ±2 s. Delay is measured from the start
of the behaviour, so it includes the time the rule has to wait (10 s for a fall, 20 s for an empty seat).

The first run was blind: the system had never seen these clips. It missed all three phone incidents, and looking into
that revealed a bug. The distance from hand to phone was measured to the *centre* of the phone, so a large phone close
to the camera counted as too far away. It is now measured to the nearest edge. **Because this fix was made after
seeing test results, the final phone score is not a blind score.** The other final scores match the blind run.

| Event | Correct | False | Missed | Precision | Recall | F1 | False alarms/hour | Mean delay |
|---|---|---|---|---|---|---|---|---|
| Fall | 3 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0 | 12.0 s |
| Door entry | 2 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0 | 0.2 s |
| Empty seat | 1 | 0 | 1 | 1.00 | 0.50 | 0.67 | 0 | 20.8 s |
| Phone use, with the wider search | 2 | 0 | 1 | 1.00 | 0.67 | 0.80 | 0 | 10.6 s |
| Phone use, after the distance fix | 1 | 0 | 2 | 1.00 | 0.33 | 0.50 | 0 | 10.3 s |
| Phone use, blind run | 0 | 0 | 3 | none raised | 0.00 | 0.00 | 0 | none raised |
| Fatigue | 0 | 0 | 2 | none raised | 0.00 | 0.00 | 0 | none raised |

Zero false alarms in 8.4 minutes is encouraging but proves little: a rate of several per hour could still go unseen.
The full output of the first two runs is in `eval/results_before_finetune.txt` (blind) and `eval/results_final.txt`.

**The wider phone search was added after seeing that t06 was missed**, and its limits were set with clips that include
the source of that scene, so catching it shows that the search works, not how often it will work on new video. The other
11 clips gave the same alerts as before. On its own the fine-tuned model also took a monitor, a wall of tools and a
drinking glass for phones. It therefore counts only phones outside the person's box, near a wrist and
small compared with the person. `python eval/run_eval.py --no-reach` runs the evaluation without it.

**The close look at hands was added for a wide corridor camera**, where a phone in front of the restricted door was
only about 25 pixels wide. On 98 frames with a phone and 78 without, labelled by eye, the person search found
10% of the phones. The hand search found 71%, but also saw a phone in 24% of the frames without one, mostly in hands on the
door handle. Single mistakes do not raise an alert, because the phone must be seen at least half of the time for 10 s.
The settings were chosen on these same frames, so expect it to do worse on new video, and expect some false alerts.
The 12-clip scores above were measured before this was added.
Live, it first raised false alerts for someone far down the corridor, so it now leaves out people that far away, and only
real checks count towards the half, not the frames in between.
`models.phone_hand: null` in `config/default.yaml` switches it off, and `python eval/run_eval.py --no-hand` runs the evaluation
without it.

### What fails, and why

| Clip | Missed | Why |
|---|---|---|
| t07 | Fatigue | The score reached the limit of 60 about 35 s into the clip. It must stay there for 10 s, but the clip ends at 42 s. The yawns themselves were hardly measured: the head tilts back or a hand covers the mouth, and the face model loses the face. Only the closed eyes raised the score |
| t08 | Fatigue | In the dark the score hovered around the limit (57–64), and the face often could not be measured |
| t05 | Phone use | The phone is far away and mostly hidden by the hand at the ear. Neither the pretrained nor the fine-tuned model detects it |
| t02 | Empty seat | The person fell beside the chair with their feet still in the seat area, so the seat counted as occupied. The L4 fall alert was raised |

Fatigue is the weakest part and should not be relied on yet. Yawning adds at most 20 points and nodding 25, so an alert
always needs closed eyes as well. The limits were not lowered to catch these clips, because
that would be tuning on the test set. The next step is to tune the score on separate recordings of tired people.

## Fine-tuning

The phone detector was fine-tuned because phone use scored worst. The result is included as `Models/phone_ft.onnx`.

- **Data:** 190 training and 67 validation images. They are 15 frames of a far-away phone call with hand-drawn boxes
  (`training/hand_labels.csv`), close-up phones with boxes drafted by the pretrained model and checked by eye, frames
  of glasses, books, cups and a laptop as "not a phone", and 160 public images
  (`harshdadiya-wappnet/phone_detection`, Apache 2.0). No test clip is included.
- **Training:** 30 epochs, first 10 layers frozen, about 3 minutes on an RTX 3070 laptop GPU.

```bash
python training/build_phone_set.py
python training/finetune_phone.py --device 0     # leave out --device to train on the CPU
python eval/run_eval.py --phone-model Models/phone_ft.onnx --no-reach
```

Validation images, at the confidence the app uses (0.4):

| Images | F1 before | F1 after |
|---|---|---|
| Phone at the ear, far away (5) | 0.00 | 0.75 |
| Close-up phones (7) | 0.83 | 0.43 |
| Public phone photos (49 phones) | 0.68 | 0.90 |
| All | 0.67 | 0.83 |

**It did not help as a replacement on the test clips.** Both models were compared before the distance fix described above, and
phone use was 0 of 3 with either. The app therefore keeps the pretrained model and uses the
fine-tuned one only for phones held away from the body and for the close look at hands (`models.phone_reach` and
`models.phone_hand` in `config/default.yaml`). As a replacement, the fine-tuned model was not scored
again after the fix. The gain on far-away phones is also weaker than it looks: those five
images come from the same recording as the training frames. The most useful next step would be a few hundred labelled
frames from the real camera.

## Speed

Laptop with an Intel Core i7-10870H and an RTX 3070 Laptop GPU, one 720p stream. The target was at least 10 fps with frame skipping.

| Measurement | Analysed fps |
|---|---|
| CPU: full evaluation, 12 clips | 11.7 |
| CPU: benchmark clip, Windows | 12.5 |
| CPU: benchmark clip, Docker | 11.6–12.4 |
| GPU: benchmark clip, Windows | 22 |

Time per stage on the benchmark clip, in ms per analysed frame:

| Stage | CPU | GPU |
|---|---|---|
| Decode | 2.5 | 2.1 |
| Detect people | 34.0 | 23.6 |
| Track | 1.0 | 0.6 |
| Phone or backup model (phone model every fourth frame, averaged) | 21.9 | 5.4 |
| Face (always on the CPU) | 17.1 | 10.5 |
| Rules | under 0.1 | under 0.1 |

The CPU uses the ONNX models. The GPU uses the PyTorch weights: ONNX Runtime on CUDA tuned itself again for every new
crop size, which cost about 0.7 s per phone check. The GPU run used a separate Python environment with CUDA, so its face
and tracking times are not directly comparable with the CPU column.

The target is met with little headroom, and the speed varies with the clip and with what else the laptop is doing. Two videos at once drop to about 5 fps each or less. Rules use video time, so a slower
computer analyses fewer frames but still measures the same durations.

To repeat it: `python scripts/benchmark.py path/to/video.mp4`, with `--device 0` for a GPU. Docker runs on the CPU only.

## What was cut

- **Recording limits:** the app does not store who acknowledged or resolved an event, when it was resolved, or when
  its level changed. There is no continuous recording between alerts.
- **Photos and the webcam are not part of the scores above.** They were only tried on a few examples: photos of a fall, phone use,
  closed eyes and a normal scene, and a simulated webcam. Photos use the larger pose model, which finds people on the
  floor more often.
- **One administrator account**, set in `.env`. There is no user management.
- **Drawing areas works on cameras and webcams**, and only as a box. For uploaded files, and for other shapes, the zones
  are in YAML. A drawn door is restricted all day; hours can only be set in YAML.
- **The open door is recognised by how much the marked area changes** compared with the closed door, leaving out the parts
  hidden by people. The door must be closed when the camera starts. The camera must not move, and a sudden change of
  light on only part of the door can look like an opening. A new look that stays the same for 10 minutes becomes the new
  "closed". It was made for, and tried on, one glass door.
- **Head nodding** contributes to the fatigue score and is unit-tested, but no clip of a person nodding off was
  available, so it has not been shown to work on video.
- **Slumping over a desk** has not been tested. The slump in the test set is onto a bed.

## Tests

```bash
python -m pytest tests        # 41 tests: rules, escalation, posture, fatigue score, zones, evidence clips, photo and webcam, blur, sign-in
```

## Where AI tools were used

Claude Code (Anthropic) was used throughout. It wrote most of the code, the tests and this README, working step by
step on the author's instructions. It also read the timestamps for the test labels and drew the hand-labelled phone
boxes. The author set the scope and made the decisions, such as CPU-only inference, the source of the test data and
the size of the training set.
