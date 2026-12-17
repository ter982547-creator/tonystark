from pathlib import Path
from time import monotonic, sleep
import zmq
from threading import Thread, Event
import cv2
import mediapipe as mp
import numpy as np
import Quartz as q
from AppKit import NSEvent

MODEL = str(Path(__file__).with_name("hand_landmarker.task"))
BUTTONS = {
    "LEFT": (q.kCGEventLeftMouseDown, q.kCGEventLeftMouseUp, q.kCGEventLeftMouseDragged, 0),
    "RIGHT": (q.kCGEventRightMouseDown, q.kCGEventRightMouseUp, q.kCGEventRightMouseDragged, 1),
}


def gesture(hand, previous="OFF"):
    def distance(i, j):
        return np.linalg.norm(hand[i] - hand[j])

    width = distance(5, 17)
    # A closed fist can also put both tips near the thumb.
    curled = sum(distance(i, 0) < distance(i-2, 0) * 1.04
                 and distance(i, i-3) < width * .95 for i in (8,12,16,20))
    if curled >= (3 if previous == "FIST" else 4) and distance(4,9) < width * 1.05:
        return "FIST"
    # Allow depth estimation error when the fingertips overlap in the image.
    gap = np.linalg.norm((hand[4] - hand[8]) * [1,1,.7]) / max(width, 1e-6)
    # Keep the ring pinch separate from the two-finger scroll.
    ring = np.linalg.norm((hand[4] - hand[16]) * [1,1,.65]) / max(width, 1e-6)
    middle_gap = distance(4, 12) / max(width, 1e-6)
    if (ring < (.53 if previous == "LEFT" else .42)
            and gap > .46 and middle_gap > max(.30, ring + .04) and curled < 3):
        return "LEFT"
    index = gap < (.54 if previous == "DOUBLE" else .46)
    if middle_gap < .30 and gap > .36 and previous != "SCROLL":
        index = False
    middle = distance(4, 12) < width * (.44 if previous in ("RIGHT","SCROLL") else .30)
    if index and middle:
        return "SCROLL"
    if index:
        return "DOUBLE"
    if middle:
        return "RIGHT"

    fingers = tuple(i for i in (8, 12, 16, 20)
                    if distance(i, 0) > 1.12 * distance(i-2, 0)
                    and distance(i, i-3) > 1.45 * distance(i-2, i-3))
    if len(fingers) == 4 and distance(4, 5) > .65 * distance(5, 17):
        return "MOVE"
    return "PAUSE"


class Mouse:
    def __init__(self):
        size = q.CGDisplayBounds(q.CGMainDisplayID()).size
        self.screen = np.array([size.width, size.height]) - 1
        self.live = False
        self.pos = self.screen / 2
        self.mode = self.pending = "OFF"
        self.since = 0
        self.last_left = -np.inf
        self.clicks = 1
        self.dragging = False
        self.double_until = -np.inf
        self.left_until = -np.inf
        self.double_interval = max(.65, NSEvent.doubleClickInterval())
        self.anchor = None

    def post(self, event):
        if self.live:
            q.CGEventPost(q.kCGHIDEventTap, event)

    def button(self, action):
        events = BUTTONS[self.mode]
        event = q.CGEventCreateMouseEvent(None, events[action], tuple(self.pos), events[3])
        q.CGEventSetIntegerValueField(event, q.kCGMouseEventClickState, self.clicks)
        self.post(event)

    def press(self, pose, now, palm):
        self.pressed_at = now
        if pose == "LEFT":
            self.left_until = now + .4
        self.mode = pose
        self.anchor = palm
        self.dragging = False
        self.clicks = 1
        if pose == "LEFT" and now - self.last_left <= self.double_interval:
            self.clicks = 2
            self.pos = self.last_pos.copy()
            self.double_until = now + .7
        self.last_left = -np.inf
        self.button(0)

    def release(self, now, palm):
        self.button(1)
        if self.mode == "LEFT" and self.clicks == 1 and not self.dragging:
            self.last_left = now
            self.last_pos = self.pos.copy()
            self.release_palm = palm.copy()
        self.mode = "PAUSE"

    def reset(self):
        if self.mode in BUTTONS:
            self.button(1)
        self.last_left = -np.inf
        self.mode = self.pending = "OFF"
        self.anchor = None

    def update(self, pose, palm, now):
        if pose == "OFF":
            self.reset()
            return
        old, elapsed = self.pending, now - self.since
        if pose != old:
            self.pending, self.since = pose, now
        if self.mode == "OFF":
            if pose != "MOVE" or now - self.since < .22:
                return
            if self.live:
                pt = q.CGEventGetLocation(q.CGEventCreate(None))
                self.pos = np.clip([pt.x, pt.y], 0, self.screen)
            self.mode, self.anchor = pose, palm
            return
        if pose == "FIST":
            pose = "SCROLL"
        # Keep scroll locked until both fingertips have lifted.
        if self.mode == "SCROLL" and pose in ("LEFT","RIGHT"):
            self.anchor = palm
            return
        # Fire once per index pinch, then wait for a stable release.
        if self.mode == "DOUBLE":
            if pose not in ("MOVE", "PAUSE") or now - self.since < .08:
                return
            self.mode, self.anchor = pose, palm
            return
        index_tap = old == "DOUBLE" and pose in ("MOVE", "PAUSE") and elapsed >= .025
        if pose == "DOUBLE" or index_tap:
            if self.mode in BUTTONS:
                self.release(now, palm)
            if self.mode == "SCROLL" or (not index_tap and now - self.since < .06):
                return
            self.last_left = -np.inf
            for count in (1, 2):
                self.mode, self.clicks = "LEFT", count
                if count == 2:
                    sleep(.055)
                self.button(0)
                try:
                    sleep(.018)
                finally:
                    self.button(1)
            print("Double click sent" if self.live else "Double click preview")
            self.double_until = now + .7
            self.mode, self.anchor = "DOUBLE", palm
            return
        was_pressed = self.mode in BUTTONS
        if was_pressed and pose != self.mode:
            self.release(now, palm)
        if pose == "SCROLL" and self.mode != "SCROLL":
            self.last_left = -np.inf
            self.mode, self.anchor = pose, palm
        elif pose in BUTTONS and self.mode != pose:
            # Reserve the first 100 ms for a second finger joining.
            if now - self.since < .10:
                return
            self.press(pose, self.since, palm)
        elif pose in ("MOVE", "PAUSE"):
            if old in ("LEFT","RIGHT") and self.mode != "SCROLL" and elapsed >= .015:
                # A short tap can finish before the hold timer expires.
                if not was_pressed:
                    self.press(old, now - elapsed, palm)
                    self.release(now, palm)
            if now - self.last_left <= self.double_interval:
                # Opening a pinch shifts the palm estimate even with a steady wrist.
                if np.linalg.norm(palm - self.release_palm) < .055:
                    self.mode, self.anchor = pose, palm
                    return
                self.last_left = -np.inf
            if self.mode != pose or old != pose:
                self.mode, self.anchor = pose, palm
                return
        if pose == "SCROLL":
            pixels = int((self.anchor[1] - palm[1]) * 1800)
            if abs(pixels) >= 8:
                self.post(q.CGEventCreateScrollWheelEvent(None, q.kCGScrollEventUnitPixel, 1, pixels))
                self.anchor = palm
        elif pose == "MOVE" or pose in BUTTONS:
            delta = (palm - self.anchor) * self.screen * [2.1, 2.6]
            if pose in ("LEFT","RIGHT") and not self.dragging:
                if now - self.pressed_at < .23 and np.linalg.norm(palm - self.anchor) < .045:
                    return
                if np.linalg.norm(delta) < 22:
                    return
                self.dragging = True
            if np.linalg.norm(delta) < 6:
                return
            self.pos = np.clip(self.pos + delta * .45, 0, self.screen)
            if self.last_left > -np.inf and np.linalg.norm(self.pos - self.last_pos) > 18:
                self.last_left = -np.inf
            self.anchor = self.anchor + (palm - self.anchor) * .45
            if pose in BUTTONS:
                self.button(2)
            else:
                self.post(q.CGEventCreateMouseEvent(None, q.kCGEventMouseMoved, tuple(self.pos), 0))


def detector():
    vision = mp.tasks.vision
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=1))


CHAINS = [(0,5,9,13,17,0), (0,1,2,3,4), (5,6,7,8),
          (9,10,11,12), (13,14,15,16), (17,18,19,20)]


def detect(context, stop):
    with context.socket(zmq.PAIR) as socket, detector() as model:
        socket.connect("inproc://hands")
        previous = "OFF"
        while not stop.is_set():
            if not socket.poll(50):
                continue
            now = socket.recv_json()
            frame = np.frombuffer(socket.recv(), np.uint8).reshape(-1,800,3)
            result = model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(now*1000))
            pose, points = "OFF", []
            if result.hand_landmarks:
                points = [(p.x,p.y,p.z) for p in result.hand_landmarks[0]]
                pose = gesture(np.array([(p.x,p.y,p.z) for p in result.hand_world_landmarks[0]]), previous)
            previous = pose
            socket.send_json(dict(time=now, pose=pose, landmarks=points))


def draw_hand(frame, points):
    xy = (points * frame.shape[1::-1]).astype(np.int32)
    for chain in CHAINS:
        cv2.polylines(frame, [xy[list(chain)]], False, (60,245,155), 3, cv2.LINE_AA)
    for pt in xy:
        cv2.circle(frame, tuple(pt), 6, (50,40,30), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(pt), 4, (50,190,255), -1, cv2.LINE_AA)


class DragBox:
    def __init__(self):
        self.center = None
        self.offset = None
        self.down = False

    def draw(self, frame, cursor, down):
        h, w = frame.shape[:2]
        if self.center is None:
            self.center = np.array([w//2, h//2])
        half = np.array([74, 36])
        hover = np.all(abs(cursor - self.center) <= half)
        if down and not self.down and hover:
            self.offset = self.center - cursor
        if not down:
            self.offset = None
        self.down = down
        held = self.offset is not None
        if held:
            self.center = np.clip(cursor + self.offset, half + [4,62], [w-5,h-5] - half)
        color = (115,245,105) if held else (245,185,60)
        a, b = self.center - half, self.center + half
        cv2.rectangle(frame, tuple(a), tuple(b), color, -1)
        if hover or held:
            cv2.rectangle(frame, tuple(a), tuple(b), (255,255,255), 3)
        cv2.putText(frame, "HELD" if held else "DRAG ME", tuple(a+[17,27]),
                    cv2.FONT_HERSHEY_SIMPLEX,.73,(35,25,15),2,cv2.LINE_AA)


def main():
    import AVFoundation as av
    device = av.AVCaptureDevice
    media = av.AVMediaTypeVideo
    if device.authorizationStatusForMediaType_(media) == av.AVAuthorizationStatusNotDetermined:
        print("Waiting for camera permission...")
        done = Event()
        device.requestAccessForMediaType_completionHandler_(media, lambda allowed: done.set())
        done.wait()
    if device.authorizationStatusForMediaType_(media) != av.AVAuthorizationStatusAuthorized:
        raise SystemExit("Allow Terminal in System Settings > Privacy & Security > Camera")
    mouse = Mouse()
    want_live = True
    next_check = 0
    if not q.CGPreflightPostEventAccess():
        print("Waiting for Accessibility permission for Terminal")
        q.CGRequestPostEventAccess()
    box = DragBox()
    title = "MediaPipe Hands | ZeroMQ"
    stop = Event()
    context = zmq.Context()
    receiver = context.socket(zmq.PAIR)
    receiver.rcvhwm = 1
    receiver.bind("inproc://hands")
    camera = cv2.VideoCapture(0)
    worker = Thread(target=detect, args=(context, stop), daemon=True)
    worker.start()
    waiting = False
    data = dict(time=0, pose="OFF", landmarks=[])
    start = monotonic()
    count = changes = fps = 0
    previous = None
    try:
        while worker.is_alive():
            ok, frame = camera.read()
            if not ok:
                print("Camera read failed")
                break
            height = round(800 * frame.shape[0] / frame.shape[1])
            frame = cv2.flip(cv2.resize(frame, (800, height)), 1)
            now = monotonic()
            if receiver.poll(0):
                data = receiver.recv_json()
                waiting = False
            if not waiting:
                receiver.send_json(now, zmq.SNDMORE)
                receiver.send(frame, copy=True)
                waiting = True
            if now - data["time"] > .3:
                data = dict(time=now, pose="OFF", landmarks=[])
            sample = frame[::32, ::32].tobytes()
            changes += sample != previous
            previous = sample
            count += 1
            if now - start >= 2:
                fps = round(count / (now - start))
                print(f"{fps} FPS, {changes}/{count} changed frames, detection age {now-data['time']:.3f}s")
                start, count, changes = now, 0, 0
            pose, palm = data["pose"], None
            if data["landmarks"]:
                points = np.array(data["landmarks"])[:, :2]
                palm = points[[0,5,9,13,17]].mean(axis=0)
                draw_hand(frame, points)
            if want_live and now >= next_check:
                next_check = now + 1
                allowed = bool(q.CGPreflightPostEventAccess())
                if allowed != mouse.live:
                    mouse.reset()
                    mouse.live = allowed
                    print("System mouse LIVE" if allowed else "Accessibility unavailable")
            mouse.update(pose, palm, data["time"])
            label = "LIVE" if mouse.live else "WINDOW"
            if now < mouse.double_until:
                label += " DOUBLE"
            elif now < mouse.left_until:
                label += " LEFT"
            lines = [f"{label}   {fps} FPS   Pose {pose}   Action {mouse.mode}",
                     "Index: double | Ring: left | Middle: right | Fist: scroll"]
            cursor = (mouse.pos/mouse.screen*[799,height-1]).astype(int)
            if want_live and not mouse.live:
                lines[0] = "WAITING FOR ACCESSIBILITY"
                lines[1] = "System Settings > Privacy & Security > Accessibility > Terminal"
            elif not mouse.live:
                lines[1] = "Palm: move | Pinch ring: drag | R: reset | Space: live | Q: quit"
                box.draw(frame, cursor, mouse.mode == "LEFT")
            cv2.rectangle(frame, (0,0), (800, 29*len(lines)), (25,25,25), -1)
            for i, line in enumerate(lines):
                cv2.putText(frame,line,(10,22+i*29),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            cv2.circle(frame, tuple(cursor), 9,(0,180,255),2)
            cv2.imshow(title,frame)
            key = cv2.waitKey(1) & 255
            if key in (27,ord("q")) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r") and not mouse.live:
                box = DragBox()
                mouse.reset()
                mouse.pos = mouse.screen / 2
            if key == 32:
                box = DragBox()
                mouse.reset()
                want_live = not want_live
                mouse.live = False
                next_check = 0
    finally:
        mouse.reset()
        stop.set()
        camera.release()
        worker.join(timeout=2)
        receiver.close(0)
        if not worker.is_alive():
            context.term()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
