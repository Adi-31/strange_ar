import cv2
import numpy as np
import time
import os
from datetime import datetime

from hand_tracker import HandTracker
from gesture_engine import (
    GestureEngine,
    GESTURE_IDLE, GESTURE_EYE, GESTURE_PORTAL,
    GESTURE_MANDALA, GESTURE_MIRROR, GESTURE_SPARKS,
    GESTURE_DISMISS,
)
from eye_of_agamotto import EyeOfAgamotto, FrameBuffer
from particles import ParticleSystem
from renderer import composite

from spells.portal import PortalSpell
from spells.mandala import MandalaSpell
from spells.mirror import MirrorSpell
from spells.sparks import SparksSpell

W, H = 640, 480

GOLD_BRIGHT = (39, 159, 239)
EYE_GREEN   = (20, 255, 57)


def make_overlay(h, w):
    return np.zeros((h, w, 4), dtype=np.uint8)


def reset_spells(spells_list):
    for s in spells_list:
        s.reset()


def draw_hud(frame, fps, gesture, particle_count):
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Gesture: {gesture}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 50), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Particles: {particle_count}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
    # Controls hint
    hints = "[q]uit [c]lear [1]portal [2]mandala [3]mirror [e]eye [s]creenshot"
    cv2.putText(frame, hints, (10, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1, cv2.LINE_AA)


def _open_camera(preferred_index=0):
    """Try preferred index, then scan 0-4. Returns (cap, index) or raises."""
    indices = [preferred_index] + [i for i in range(5) if i != preferred_index]
    for idx in indices:
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            continue
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"Camera opened at index {idx} "
                  f"({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                  f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")
            return cap, idx
        cap.release()
    raise RuntimeError(
        "No working camera found (indices 0-4 all failed).\n"
        "On macOS: System Settings → Privacy & Security → Camera → "
        "enable access for Terminal (or your IDE).\n"
        "Then re-run: python3 main.py"
    )


def main():
    try:
        cap, cam_idx = _open_camera(0)
    except RuntimeError as e:
        print(f"\nERROR: {e}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.7)
    gesture_engine = GestureEngine(frame_w=W, frame_h=H)
    particle_system = ParticleSystem()

    frame_buffer = FrameBuffer(maxlen=150)
    eye = EyeOfAgamotto(frame_buffer)

    portal  = PortalSpell()
    mandala = MandalaSpell()
    mirror  = MirrorSpell()
    sparks  = SparksSpell()
    all_spells = [portal, mandala, mirror, sparks]

    frame_count = 0
    fps = 30.0
    fps_alpha = 0.1
    prev_gesture = GESTURE_IDLE
    _forced_eye = False
    _cooldown = 0          # frames remaining where no spell can activate

    os.makedirs("screenshots", exist_ok=True)

    print("Doctor Strange AR — press 'q' to quit")

    while True:
        t0 = time.perf_counter()

        ret, frame = cap.read()
        if not ret or frame is None:
            print("Camera read failed — device disconnected or permission revoked.")
            break

        # Step 1-2: flip
        frame = cv2.flip(frame, 1)

        # Step 3: buffer BEFORE any drawing
        frame_buffer.append(frame.copy())

        # Step 4: track hands
        hand_data = tracker.process(frame)

        # Step 5: gesture
        gesture = gesture_engine.update(hand_data, tracker)

        # Step 6: update spells based on gesture
        # --- Eye of Agamotto ---
        if gesture == GESTURE_EYE or _forced_eye:
            if eye.state == "IDLE":
                eye.activate()
        else:
            if eye.state != "IDLE" and not _forced_eye:
                eye.release()

        # --- Activate / deactivate spells ---

        pt = gesture_engine.portal_tracker
        _cooldown = max(0, _cooldown - 1)

        if gesture == GESTURE_DISMISS:
            reset_spells(all_spells)
            particle_system.clear()
            gesture_engine.portal_tracker.reset()
            _cooldown = 50    # block re-activation for ~1.5 s

        elif _cooldown == 0:
            if gesture == GESTURE_PORTAL:
                # Spawn a NEW portal — coexists with existing ones
                portal.trigger_burst(pt.center[0], pt.center[1], pt.radius)
            elif gesture == GESTURE_MANDALA and not mandala.active:
                mandala.start()
            elif gesture == GESTURE_MIRROR:
                if not mirror.active and not mirror._shattering:
                    mirror.start()

        if mirror.active and not mirror._shattering and gesture != GESTURE_MIRROR:
            mirror.stop()

        # Portal drawing-arc preview — show whenever a circle is being drawn
        if (_cooldown == 0
                and gesture not in (GESTURE_PORTAL, GESTURE_DISMISS)
                and len(hand_data) >= 2
                and pt.completion > 0.04):
            portal.update_drawing(pt.trail, pt.completion,
                                  pt.center[0], pt.center[1], pt.radius)
        else:
            portal.cancel_drawing()

        if gesture == GESTURE_SPARKS:
            if not sparks.active:
                sparks.start()
        elif sparks.active and gesture not in (GESTURE_SPARKS,):
            sparks.stop()

        prev_gesture = gesture

        # Step 7: Eye of Agamotto render
        right_wrist_x = None
        for h_data in hand_data:
            if h_data["label"] == "Right":
                right_wrist_x = h_data["lm_px"][0][0]
                break

        frame = eye.render(frame, frame_count, right_wrist_x)

        # Step 8: Spells + particles only when eye is IDLE
        h_px, w_px = frame.shape[:2]
        if eye.state == "IDLE":
            overlay = make_overlay(h_px, w_px)

            # Mirror remap frame first
            if mirror.active or mirror._shattering:
                frame = mirror.apply_remap(frame)
                mirror.update(hand_data, tracker, overlay, particle_system)

            # Portal lens distortion modifies frame BEFORE overlay drawing
            portal.pre_render(frame)
            portal.update(hand_data, tracker, overlay, particle_system)

            if mandala.active:
                mandala.update(hand_data, tracker, overlay, particle_system)

            if sparks.active:
                sparks.update(hand_data, tracker, overlay, particle_system)

            particle_system.update()
            particle_system.render(overlay)

            composite(frame, overlay)

        # Step 9: HUD
        draw_hud(frame, fps, gesture, particle_system.count)

        # Step 10: show
        cv2.imshow("Doctor Strange AR", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') or key == 27:   # 'c' or Escape
            reset_spells(all_spells)
            particle_system.clear()
            gesture_engine.portal_tracker.reset()
            _cooldown = 50
        elif key == ord('r'):
            reset_spells(all_spells)
            particle_system.clear()
            eye.release()
            _forced_eye = False
            gesture_engine.portal_tracker.reset()
        elif key == ord('1'):
            # Random offset so repeated presses spawn new portals at different spots
            import random as _r
            ox = w_px // 2 + _r.randint(-120, 120)
            oy = h_px // 2 + _r.randint(-80, 80)
            portal.trigger_burst(ox, oy, _r.randint(90, 160))
        elif key == ord('2'):
            reset_spells(all_spells)
            mandala.start()
        elif key == ord('3'):
            reset_spells([portal, mandala, sparks])
            mirror.start()
        elif key == ord('e'):
            _forced_eye = not _forced_eye
            if _forced_eye:
                eye.force_active()
            else:
                eye.release()
                _forced_eye = False
        elif key == ord('['):
            eye.scrub_offset = min(eye.scrub_offset + 30,
                                   frame_buffer.length() - 1)
        elif key == ord(']'):
            eye.scrub_offset = max(eye.scrub_offset - 30, 0)
        elif key == ord('s'):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"screenshots/strange_{ts}.png"
            cv2.imwrite(path, frame)
            print(f"Screenshot saved: {path}")
            # Also save a buffer frame from 1 second ago
            buf_frame = frame_buffer.get_frame(30)
            cv2.imwrite(f"screenshots/buffer30_{ts}.png", buf_frame)

        frame_count += 1
        elapsed = time.perf_counter() - t0
        instant_fps = 1.0 / max(elapsed, 1e-6)
        fps = fps * (1 - fps_alpha) + instant_fps * fps_alpha

    cap.release()
    cv2.destroyAllWindows()
    tracker.close()


if __name__ == "__main__":
    main()
