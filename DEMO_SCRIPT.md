# Demo video script (about 4 min 45 s, limit 5 min)

## Before you record

1. In `.env`, use a password you don't mind showing. Don't open `.env` on screen.
2. Run `docker compose --profile rtsp up --build -d` and wait until it has finished. Turn your speakers on, and record
   the computer's sound: the alerts are audible.
3. Find the address with `docker compose port api 8000` and open it in the browser.
4. Upload one clip as a trial, so you know how long the first alert takes on your laptop.
5. Run **one source at a time**. Two at once are slow.
6. Close other heavy programs. Cut the waiting time out of the video afterwards.
7. Click "Acknowledge all", so old alerts don't distract.
8. Keep the README open in a second tab, at "Evaluation".

## Script

### 0:00–0:25 Introduction
**Show:** the sign-in page.

> "This is a monitoring service for control-room operators. It watches a camera, a webcam or an uploaded photo or video, and raises an
> alert for five things: an empty seat, phone use, fatigue, a fall, and entry through a restricted door. Everything
> runs locally on the CPU. No cloud AI is used."

### 0:25–0:50 Starting it
**Show:** the terminal with `docker compose ps`, then sign in.

> "One command starts it: docker compose up. There is a database, an API that also serves the dashboard, and a
> separate worker for the video, so heavy processing never blocks the dashboard. Docker picks a free port."

### 0:50–1:35 A fall
**Do:** Upload a photo or video → `t03_falls_partly_out_of_view.mp4`, room settings "Standard".
The fall alert comes about 27 s into the video.

> "I'm uploading a clip where someone falls from a chair. The five cards are the five alert types, each with
> its level and rule. When something starts to go wrong, the card counts down to the alert."

**Let the sound and the pop-up be noticed. After 5 s, click "See what happened".**

> "The person has been down without moving for ten seconds, so this is a level 4 Emergency, the highest level. It is stored with
> a snapshot and a ten-second clip, five seconds either side of the alert. I can acknowledge it, and later resolve it."

**Do:** click Acknowledge, then Close.

### 1:35–2:20 Door and empty seat
**Do:** Upload a photo or video → `t01_leaves_seat_returns.mp4`, room settings "Sample chair".
The door alert comes at about 15 s and the empty-seat alert at about 34 s.

> "This camera has its own settings file with a seat area and a door area. A new camera needs a new YAML file, not new
> code. The operator gets up and stands at the door, which is an alert at once. After twenty seconds with the seat
> empty, there is a second alert. If nobody acknowledged it within two minutes, it would rise to level 4."

### 2:20–3:05 Live webcam
**Do:** Use my webcam → Start checking. Hold up your phone for 10 seconds and wait for the sound. Then click "Mark the
restricted door", drag a box closely around a closed door in the picture, open the door, and press Stop.

> "It also works live. I'm holding my phone, the card counts down, and after ten seconds I get the alert. I can also
> draw the restricted door on the picture, and opening it raises an alert at once. Real control rooms would use an RTSP camera. That works the same way, and if the camera drops out, the worker reconnects."

### 3:05–4:05 Results and what fails
**Show:** the README score table, then the "What fails, and why" table.

> "I tested it on twelve labelled clips, about eight minutes in total. It found all three falls, both door entries, one
> of two empty seats, two of three phone uses, and neither fatigue case. There were no false alarms, but eight minutes
> is too short to prove much."

> "Fatigue is the weakest part. People cover their mouth or tilt their head back when they yawn, and the face model loses the face. I did
> not lower the limits to catch these clips, because that would be tuning on the test set. The phone score was zero at
> first. That led me to a bug in the distance check, and I later added a wider search for phones held away from the body. So the final phone score is not
> a blind score, and the README says so."

### 4:05–4:30 Fine-tuning and speed
**Show:** the README fine-tuning table, then the speed table.

> "I fine-tuned the phone detector on 190 images. On the validation images F1 rose from 0.67 to 0.83, but the test clips
> did not improve when it replaced the original model. The app keeps the original and uses the fine-tuned one only for
> phones held away from the body. Speed is about twelve frames per second on a laptop CPU, and
> twenty-two on its GPU. The target was ten."

### 4:30–4:45 Close
**Show:** the dashboard.

> "Next, I would collect labelled frames from the real control-room camera, for phone use and fatigue first. Thank you."

## Be ready to answer

- **Why is the fall itself not in the clip?** The clip is centred on the alert, which comes ten seconds after the fall.
- **Why YOLO11n-pose?** One small model gives both the person boxes and the joints, and it is fast enough on a CPU.
- **Why are there no false alarms?** The set is small. Several per hour could still go unseen.
- **How was AI used?** As the README says: Claude Code wrote most of the code and helped with the labels.
