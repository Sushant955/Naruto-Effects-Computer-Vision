import cv2
import numpy as np
import sys
import math
import random
import time
from collections import deque
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response

# MediaPipe imports
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_draw_styles = mp.solutions.drawing_styles

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# MEDIA PIPE SETUP
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# CONSTANTS
TIPS = [4, 8, 12, 16, 20]
BASES = [2, 6, 10, 14, 18]

MAX_PARTICLES = 500
SMOOTHING_HISTORY = 8

LEFT_EYE_CENTER = 468
RIGHT_EYE_CENTER = 473


# FINGER DETECTION
def get_fingers(lm, label):
    fingers = []

    if label == "Right":
        fingers.append(1 if lm[4].x < lm[3].x else 0)
    else:
        fingers.append(1 if lm[4].x > lm[3].x else 0)

    for tip, base in zip(TIPS[1:], BASES[1:]):
        fingers.append(1 if lm[tip].y < lm[base].y else 0)

    return fingers


# GESTURE RECOGNITION
def recognize_gesture(fingers_list, landmarks_list):

    if not fingers_list:
        return None

    if len(fingers_list) == 2:

        f1, f2 = fingers_list[0], fingers_list[1]

        w1 = landmarks_list[0].landmark[0]
        w2 = landmarks_list[1].landmark[0]

        dist = math.sqrt(
            (w1.x - w2.x) ** 2 +
            (w1.y - w2.y) ** 2
        )

        if f1 == [0, 0, 0, 0, 0] and f2 == [0, 0, 0, 0, 0] and dist < 0.2:
            return "AMATERASU"

        if (
            f1[1] == 1 and f1[2] == 1 and f1[3] == 0 and f1[4] == 0
            and f2[1] == 1 and f2[2] == 1 and f2[3] == 0 and f2[4] == 0
        ):
            return "SUSANOO"

    f = fingers_list[0]

    if f == [0, 0, 0, 0, 0]:
        return "KATON"

    if f[1] == 1 and f[2] == 1 and f[3] == 0 and f[4] == 0:
        return "CHIDORI"

    if f == [1, 1, 1, 1, 1]:
        return "RASENGAN"

    if f[1] == 1 and f[2] == 0 and f[3] == 0 and f[4] == 1:
        return "SHARINGAN"

    if f[1] == 1 and f[2] == 0 and f[3] == 0 and f[4] == 0:
        return "TAJUU_KAGE"

    if f == [1, 0, 0, 0, 0]:
        return "AMATERASU"

    if f[0] == 0 and f[1] == 1 and f[2] == 1 and f[3] == 1 and f[4] == 1:
        return "BYAKUGAN"

    if f[0] == 0 and f[1] == 0 and f[2] == 1 and f[3] == 1 and f[4] == 1:
        return "SUITON"

    return None


# PARTICLE SYSTEM
class Particle:

    def __init__(
        self, x, y, color,
        vx=None, vy=None,
        size=None, life=None,
        ptype="normal"
    ):

        self.x = float(x)
        self.y = float(y)
        self.color = list(color)

        self.vx = vx if vx is not None else random.uniform(-4, 4)
        self.vy = vy if vy is not None else random.uniform(-8, -1)

        self.size = size if size is not None else random.randint(3, 10)
        self.life = life if life is not None else random.uniform(0.5, 1.5)

        self.born = time.time()
        self.ptype = ptype
        self.trail = deque(maxlen=5)

    @property
    def alive(self):
        return (time.time() - self.born) < self.life

    def update(self):

        self.trail.append((self.x, self.y))

        if self.ptype == "fire":
            self.vx += random.uniform(-0.5, 0.5)
            self.vy -= 0.1
            self.color[0] = max(0, self.color[0] - 5)

        elif self.ptype == "spark":
            self.vy += 0.5
            self.size *= 0.95

        elif self.ptype == "smoke":
            self.vy -= 0.5
            self.vx += random.uniform(-0.5, 0.5)
            self.size *= 1.05
            self.color = [200, 200, 200]

        self.x += self.vx
        self.y += self.vy


particles = []


def manage_particles(frame, canvas_glow):

    global particles

    particles = [p for p in particles if p.alive]

    for p in particles:

        age = (time.time() - p.born) / p.life
        alpha = 1.0 - age

        if len(p.trail) > 1:

            for i in range(len(p.trail) - 1):

                pt1 = (
                    int(p.trail[i][0]),
                    int(p.trail[i][1])
                )

                pt2 = (
                    int(p.trail[i + 1][0]),
                    int(p.trail[i + 1][1])
                )

                cv2.line(frame, pt1, pt2, p.color, 1)

        px = int(p.x)
        py = int(p.y)
        ps = max(1, int(p.size * alpha))

        if 0 <= px < frame.shape[1] and 0 <= py < frame.shape[0]:

            cv2.circle(canvas_glow, (px, py), ps, p.color, -1)

            cv2.circle(
                frame,
                (px, py),
                max(1, ps // 2),
                (255, 255, 255),
                -1
            )

        p.update()


# JUTSU TEXT
def draw_jutsu_text(frame, text, color):

    h, w = frame.shape[:2]

    scale = 1.2
    thickness = 3

    (tw, th), _ = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_TRIPLEX,
        scale,
        thickness
    )

    x = (w - tw) // 2
    y = h - 50

    cv2.putText(
        frame, text, (x + 3, y + 3),
        cv2.FONT_HERSHEY_TRIPLEX,
        scale, (0, 0, 0), thickness + 2
    )

    cv2.putText(
        frame, text, (x, y),
        cv2.FONT_HERSHEY_TRIPLEX,
        scale, color, thickness
    )


# KATON FIRE
def draw_fire_advanced(frame, cx, cy, canvas_glow):

    cv2.circle(canvas_glow, (cx, cy), 50, (0, 100, 255), -1)

    for _ in range(10):

        particles.append(
            Particle(
                cx + random.randint(-20, 20),
                cy + random.randint(-10, 10),
                color=(
                    random.randint(0, 50),
                    random.randint(50, 200),
                    255
                ),
                vx=random.uniform(-3, 3),
                vy=random.uniform(-10, -3),
                size=random.randint(10, 25),
                life=random.uniform(0.4, 0.8),
                ptype="fire"
            )
        )

    if random.random() < 0.2:

        particles.append(
            Particle(
                cx, cy,
                (50, 50, 50),
                vy=-3,
                size=20,
                life=1.5,
                ptype="smoke"
            )
        )


# CHIDORI
def draw_chidori_advanced(frame, cx, cy, canvas_glow, t):

    cv2.circle(canvas_glow, (cx, cy), 60, (255, 180, 0), -1)
    cv2.circle(frame, (cx, cy), 15, (255, 255, 255), -1)

    for _ in range(12):

        angle = random.uniform(0, 2 * math.pi)
        length = random.randint(60, 150)

        x2 = int(cx + math.cos(angle) * length)
        y2 = int(cy + math.sin(angle) * length)

        pts = [(cx, cy)]

        for i in range(1, 6):

            px = cx + int((x2 - cx) * i / 6) + random.randint(-20, 20)
            py = cy + int((y2 - cy) * i / 6) + random.randint(-20, 20)

            pts.append((px, py))

        pts.append((x2, y2))

        for i in range(len(pts) - 1):

            cv2.line(
                canvas_glow,
                pts[i],
                pts[i + 1],
                (255, 255, 255),
                3
            )

            cv2.line(
                frame,
                pts[i],
                pts[i + 1],
                (200, 200, 255),
                1
            )

    if random.random() < 0.5:

        angle = random.uniform(0, 2 * math.pi)
        vel = random.uniform(5, 15)

        particles.append(
            Particle(
                cx, cy,
                (255, 255, 255),
                vx=math.cos(angle) * vel,
                vy=math.sin(angle) * vel,
                size=3,
                life=0.3,
                ptype="spark"
            )
        )


# RASENGAN
def draw_rasengan_advanced(frame, cx, cy, canvas_glow, t):

    for i in range(5):

        radius = int(
            80 - i * 15 + 5 * math.sin(t * 5 + i)
        )

        cv2.circle(
            canvas_glow,
            (cx, cy),
            radius,
            (255, 150, 0),
            -1
        )

    for i in range(100):

        angle = (t * 10 + i * 5) * math.pi / 180

        r = i * 0.8
        rot_angle = angle + t * 5

        px = int(cx + r * math.cos(rot_angle))
        py = int(cy + r * math.sin(rot_angle))

        color = (
            255,
            int(150 + i),
            int(50 + i * 2)
        )

        cv2.circle(frame, (px, py), 2, color, -1)
        cv2.circle(canvas_glow, (px, py), 4, color, -1)

    cv2.circle(frame, (cx, cy), 15, (255, 255, 255), -1)

    draw_jutsu_text(frame, "RASENGAN !", (200, 100, 0))


# SHARINGAN
def draw_sharingan_advanced(frame, eye_positions, canvas_glow, t):

    for ex, ey in eye_positions:

        radius = 30

        cv2.circle(
            canvas_glow,
            (ex, ey),
            int(radius * 1.5),
            (0, 0, 200),
            -1
        )

        cv2.circle(
            frame,
            (ex, ey),
            radius,
            (0, 0, 150),
            -1
        )

        cv2.circle(
            frame,
            (ex, ey),
            int(radius * 0.7),
            (0, 0, 0),
            2
        )

        cv2.circle(
            frame,
            (ex, ey),
            int(radius * 0.4),
            (0, 0, 0),
            -1
        )

        for i in range(3):

            angle = t * 4 + i * (2 * math.pi / 3)

            dist = radius * 0.55

            tx = int(ex + dist * math.cos(angle))
            ty = int(ey + dist * math.sin(angle))

            cv2.circle(
                frame,
                (tx, ty),
                int(radius * 0.15),
                (0, 0, 0),
                -1
            )

            tail_x = int(
                tx - (radius * 0.2) * math.cos(angle - 0.5)
            )

            tail_y = int(
                ty - (radius * 0.2) * math.sin(angle - 0.5)
            )

            cv2.line(
                frame,
                (tx, ty),
                (tail_x, tail_y),
                (0, 0, 0),
                int(radius * 0.1)
            )

    draw_jutsu_text(frame, "SHARINGAN !", (0, 0, 255))


# BYAKUGAN
def draw_byakugan_advanced(frame, eye_positions, canvas_glow, t):

    for ex, ey in eye_positions:

        radius = 30

        for i in range(0, 360, 15):

            angle = (i + t * 10) * math.pi / 180

            length = radius * 3 + random.randint(-5, 5)

            x2 = int(ex + length * math.cos(angle))
            y2 = int(ey + length * math.sin(angle))

            cv2.line(
                frame,
                (ex, ey),
                (x2, y2),
                (180, 160, 160),
                1
            )

        cv2.circle(
            frame,
            (ex, ey),
            radius,
            (240, 240, 240),
            -1
        )

        cv2.circle(
            frame,
            (ex, ey),
            int(radius * 0.6),
            (40, 40, 40),
            -1
        )

        cv2.circle(
            canvas_glow,
            (ex, ey),
            int(radius * 1.2),
            (200, 200, 200),
            -1
        )

    draw_jutsu_text(frame, "BYAKUGAN !", (255, 255, 255))


# AMATERASU
def draw_amaterasu_advanced(frame, cx, cy, canvas_glow):

    for _ in range(8):

        particles.append(
            Particle(
                cx + random.randint(-40, 40),
                cy + random.randint(-20, 20),
                color=(10, 10, 10),
                vx=random.uniform(-1, 1),
                vy=random.uniform(-4, -1),
                size=random.randint(20, 50),
                life=random.uniform(1.0, 2.0),
                ptype="smoke"
            )
        )

    cv2.circle(
        canvas_glow,
        (cx, cy),
        50,
        (150, 0, 150),
        -1
    )

    cv2.circle(
        frame,
        (cx, cy),
        30,
        (0, 0, 0),
        -1
    )

    draw_jutsu_text(frame, "AMATERASU !", (100, 0, 100))


# SUITON
def draw_suiton_advanced(frame, cx, cy, canvas_glow, t):

    h, w = frame.shape[:2]

    for _ in range(15):

        particles.append(
            Particle(
                cx + random.randint(-100, 100),
                cy + 50,
                color=(255, 150, 50),
                vx=random.uniform(-4, 4),
                vy=random.uniform(-12, -6),
                size=random.randint(5, 12),
                life=1.0,
                ptype="spark"
            )
        )

    pts = []

    for x in range(0, w, 30):

        y = int(
            h / 2 + 50 * math.sin(x * 0.02 + t * 4)
        )

        pts.append([x, y])

    pts = np.array(pts, np.int32).reshape((-1, 1, 2))

    cv2.polylines(
        frame,
        [pts],
        False,
        (255, 200, 100),
        5
    )

    cv2.fillPoly(
        canvas_glow,
        [pts],
        (255, 200, 100)
    )

    draw_jutsu_text(frame, "SUITON !", (255, 150, 0))


# SUSANOO
def draw_susanoo_advanced(frame, cx, cy, canvas_glow, t):

    h, w = frame.shape[:2]

    purple = (180, 0, 180)
    white = (255, 255, 255)

    cv2.line(
        canvas_glow,
        (cx, 0),
        (cx, h),
        purple,
        10
    )

    rib_cycle = math.sin(t * 2) * 20

    for i in range(4):

        y_offset = cy - 150 + i * 80
        rib_width = 200 - i * 20

        cv2.line(
            frame,
            (cx, y_offset),
            (cx - rib_width, y_offset + 50 + int(rib_cycle)),
            purple,
            8
        )

        cv2.line(
            canvas_glow,
            (cx, y_offset),
            (cx - rib_width, y_offset + 50 + int(rib_cycle)),
            white,
            15
        )

        cv2.line(
            frame,
            (cx, y_offset),
            (cx + rib_width, y_offset + 50 + int(rib_cycle)),
            purple,
            8
        )

        cv2.line(
            canvas_glow,
            (cx, y_offset),
            (cx + rib_width, y_offset + 50 + int(rib_cycle)),
            white,
            15
        )

    if random.random() < 0.3:

        particles.append(
            Particle(
                random.randint(0, w),
                random.randint(0, h),
                color=(150, 50, 150),
                vy=-2,
                size=20,
                life=1.0,
                ptype="smoke"
            )
        )

    draw_jutsu_text(frame, "SUSANOO !", (200, 0, 200))


# TAJUU KAGE BUNSHIN
def draw_tajuu_advanced(frame, t):

    global particles

    h, w = frame.shape[:2]

    M_left = np.float32([
        [1, 0, -180],
        [0, 1, 0]
    ])

    clone_left = cv2.warpAffine(
        frame,
        M_left,
        (w, h)
    )

    M_right = np.float32([
        [1, 0, 180],
        [0, 1, 0]
    ])

    clone_right = cv2.warpAffine(
        frame,
        M_right,
        (w, h)
    )

    cv2.addWeighted(
        frame, 0.7,
        clone_left, 0.3,
        0, frame
    )

    cv2.addWeighted(
        frame, 0.7,
        clone_right, 0.3,
        0, frame
    )

    if random.random() < 0.4:

        pos_x = random.choice([
            w // 2 - 180,
            w // 2 + 180
        ])

        pos_y = random.randint(
            h // 3,
            h // 2 + 50
        )

        particles.append(
            Particle(
                pos_x,
                pos_y,
                color=(240, 240, 240),
                vx=random.uniform(-1, 1),
                vy=random.uniform(-2, 1),
                size=random.randint(30, 60),
                life=random.uniform(0.6, 1.2),
                ptype="smoke"
            )
        )

    draw_jutsu_text(
        frame,
        "TAJUU KAGE BUNSHIN !",
        (255, 255, 255)
    )


# ==========================================
# BROWSER WEBCAM SERVER FOR GITHUB CODESPACES
# ==========================================

app = FastAPI(title="Naruto Jutsu Browser Camera")

gesture_history = deque(maxlen=SMOOTHING_HISTORY)
t = 0.0
prev_time = time.time()


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Naruto Jutsu Camera</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body {
                background: #111;
                color: white;
                text-align: center;
                font-family: Arial, sans-serif;
                margin: 20px;
            }
            img {
                width: 95%;
                max-width: 900px;
                border: 3px solid #ff6600;
                border-radius: 12px;
            }
            button {
                padding: 12px 24px;
                margin: 10px;
                font-size: 17px;
                cursor: pointer;
            }
            video, canvas { display: none; }
        </style>
    </head>
    <body>
        <h1>Naruto Jutsu Camera</h1>
        <p>Allow camera access, then show your hand gestures.</p>

        <button onclick="startCamera()">START CAMERA</button>
        <button onclick="stopCamera()">STOP CAMERA</button>

        <p id="status">Camera stopped</p>

        <video id="video" autoplay playsinline></video>
        <canvas id="canvas"></canvas>
        <img id="screen" alt="Processed camera feed">

        <script>
            const video = document.getElementById("video");
            const canvas = document.getElementById("canvas");
            const screen = document.getElementById("screen");
            const statusText = document.getElementById("status");

            let stream = null;
            let running = false;
            let busy = false;
            let previousURL = null;

            async function startCamera() {
                if (running) return;

                try {
                    stream = await navigator.mediaDevices.getUserMedia({
                        video: { width: 640, height: 480 },
                        audio: false
                    });

                    video.srcObject = stream;
                    await video.play();

                    running = true;
                    statusText.innerText = "Camera running!";
                    processFrames();

                } catch (error) {
                    statusText.innerText = "Camera error: " + error.message;
                }
            }

            function stopCamera() {
                running = false;

                if (stream) {
                    stream.getTracks().forEach(track => track.stop());
                    stream = null;
                }

                video.srcObject = null;
                statusText.innerText = "Camera stopped";
            }

            async function processFrames() {
                if (!running) return;

                if (!busy && video.videoWidth > 0) {
                    busy = true;

                    try {
                        canvas.width = video.videoWidth;
                        canvas.height = video.videoHeight;

                        const ctx = canvas.getContext("2d");
                        ctx.drawImage(video, 0, 0);

                        const blob = await new Promise(resolve =>
                            canvas.toBlob(resolve, "image/jpeg", 0.75)
                        );

                        if (blob && running) {
                            const response = await fetch("/process", {
                                method: "POST",
                                headers: { "Content-Type": "image/jpeg" },
                                body: blob
                            });

                            if (!response.ok) {
                                throw new Error("Server returned HTTP " + response.status);
                            }

                            const imageBlob = await response.blob();
                            const imageURL = URL.createObjectURL(imageBlob);
                            const oldURL = previousURL;

                            screen.onload = () => {
                                if (oldURL) URL.revokeObjectURL(oldURL);
                            };

                            screen.src = imageURL;
                            previousURL = imageURL;
                        }

                    } catch (error) {
                        statusText.innerText = "Processing error: " + error.message;

                    } finally {
                        busy = false;
                    }
                }

                if (running) {
                    setTimeout(processFrames, 100);
                }
            }
        </script>
    </body>
    </html>
    """


@app.post("/process")
async def process_frame(request: Request):
    global t, prev_time

    try:
        data = await request.body()

        image_array = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if frame is None:
            return Response(status_code=400, content="Invalid image")

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        glow_layer = np.zeros_like(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # HAND DETECTION
        result = hands.process(rgb)

        fingers_list = []
        landmarks_list = []
        centers = []

        if result.multi_hand_landmarks:

            for hand_lm, hand_info in zip(
                result.multi_hand_landmarks,
                result.multi_handedness
            ):

                label = hand_info.classification[0].label
                lm = hand_lm.landmark

                fingers = get_fingers(lm, label)

                fingers_list.append(fingers)
                landmarks_list.append(hand_lm)

                wrist = lm[0]

                centers.append((
                    int(wrist.x * w),
                    int(wrist.y * h)
                ))

                mp_drawing.draw_landmarks(
                    frame,
                    hand_lm,
                    mp_hands.HAND_CONNECTIONS
                )

        cx = w // 2
        cy = h // 2

        if centers:

            cx = int(
                sum(point[0] for point in centers) / len(centers)
            )

            cy = int(
                sum(point[1] for point in centers) / len(centers)
            )

        # FACE AND EYE DETECTION
        face_result = face_mesh.process(rgb)

        eye_positions = []

        if face_result.multi_face_landmarks:

            face_landmarks = face_result.multi_face_landmarks[0]

            left_eye = face_landmarks.landmark[LEFT_EYE_CENTER]
            right_eye = face_landmarks.landmark[RIGHT_EYE_CENTER]

            eye_positions = [
                (int(left_eye.x * w), int(left_eye.y * h)),
                (int(right_eye.x * w), int(right_eye.y * h))
            ]

        # GESTURE RECOGNITION
        current_raw_gesture = recognize_gesture(
            fingers_list,
            landmarks_list
        )

        gesture_history.append(current_raw_gesture)

        gesture = None

        valid_gestures = [
            item for item in gesture_history
            if item is not None
        ]

        if valid_gestures:

            gesture = max(
                set(valid_gestures),
                key=valid_gestures.count
            )

        # JUTSU ANIMATIONS
        if gesture == "KATON":

            draw_fire_advanced(
                frame, cx, cy, glow_layer
            )

        elif gesture == "AMATERASU":

            draw_amaterasu_advanced(
                frame, cx, cy, glow_layer
            )

        elif gesture == "CHIDORI":

            draw_chidori_advanced(
                frame, cx, cy, glow_layer, t
            )

        elif gesture == "SUSANOO":

            draw_susanoo_advanced(
                frame, cx, cy, glow_layer, t
            )

        elif gesture == "RASENGAN":

            draw_rasengan_advanced(
                frame, cx, cy, glow_layer, t
            )

        elif gesture == "SHARINGAN":

            if not eye_positions:
                eye_positions = [(cx, cy)]

            draw_sharingan_advanced(
                frame, eye_positions, glow_layer, t
            )

        elif gesture == "TAJUU_KAGE":

            draw_tajuu_advanced(frame, t)

        elif gesture == "BYAKUGAN":

            if not eye_positions:
                eye_positions = [(cx, cy)]

            draw_byakugan_advanced(
                frame, eye_positions, glow_layer, t
            )

        elif gesture == "SUITON":

            draw_suiton_advanced(
                frame, cx, cy, glow_layer, t
            )

        # PARTICLES
        manage_particles(
            frame,
            glow_layer
        )

        # GLOW EFFECT
        glow_layer = cv2.GaussianBlur(
            glow_layer,
            (21, 21),
            0
        )

        cv2.add(
            frame,
            glow_layer,
            frame
        )

        # FPS
        current_time = time.time()

        fps = 1 / max(
            current_time - prev_time,
            0.001
        )

        prev_time = current_time

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (w - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # SHOW ACTIVE JUTSU
        if gesture:

            cv2.rectangle(
                frame,
                (10, 10),
                (400, 45),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                frame,
                f"Jutsu: {gesture}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 200),
                2
            )

        t += 0.05

        # SEND PROCESSED IMAGE TO BROWSER
        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if not success:
            return Response(status_code=500, content="Image encoding failed")

        return Response(
            content=encoded.tobytes(),
            media_type="image/jpeg"
        )

    except Exception as error:
        print("Frame processing error:", repr(error))
        return Response(status_code=500, content="Frame processing failed")


print("Naruto Jutsu Browser Camera Server Ready")