import os, sys, time
import cv2
import mediapipe as mp
import numpy as np
import mmap
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import src.scripts.mathhelpers as mathhelpers
import src.scripts.renderinghelpers as renderinghelpers

hand_base_options = python.BaseOptions(model_asset_path="assets/hand_landmarker.task")
hand_options = vision.HandLandmarkerOptions(base_options=hand_base_options,
                                         num_hands=2,
                                         min_hand_detection_confidence=0.7,
                                         min_hand_presence_confidence=0.7,
                                         min_tracking_confidence=0.7)
hand_detector = vision.HandLandmarker.create_from_options(hand_options)
print("HandLandmarker model loaded successfully.")

face_base_options = python.BaseOptions(model_asset_path="assets/face_landmarker.task")
face_options = vision.FaceLandmarkerOptions(base_options=face_base_options,
                                           min_face_detection_confidence=0.7,
                                           min_face_presence_confidence=0.7,
                                           min_tracking_confidence=0.7)
face_detector = vision.FaceLandmarker.create_from_options(face_options)
print("FaceLandmarker model loaded successfully.")

cap = cv2.VideoCapture(0)
print("Webcam initialized successfully.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 2)
    h, w,_ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Hand tracking
    hand_results = hand_detector.detect(mp_image)
    if hand_results.hand_landmarks:
        for hand_landmarks in hand_results.hand_landmarks:
            hand_reordered = [[hand_landmarks[4], hand_landmarks[8], hand_landmarks[12], hand_landmarks[16], hand_landmarks[20]],
                              [hand_landmarks[3], hand_landmarks[7], hand_landmarks[11], hand_landmarks[15], hand_landmarks[19]],
                              [hand_landmarks[2], hand_landmarks[6], hand_landmarks[10], hand_landmarks[14], hand_landmarks[18]],
                              [hand_landmarks[1], hand_landmarks[5], hand_landmarks[9], hand_landmarks[13], hand_landmarks[17]]]
            
            palm_color = (0, 0, 255) # Red
            knuckle_color = (0, 255, 255) # Yellow
            lower_joint_color = (0, 255, 0) # Green
            upper_joint_color = (255, 255, 0) # Cyan
            fingertip_color = (255, 0, 255) # Pink

            palm_horizon_angle = mathhelpers.horizon_angle(hand_landmarks[0], hand_reordered[3][2])
            palm_pos = (int(hand_landmarks[0].x * w), int(hand_landmarks[0].y * h))
            cv2.putText(frame, f"{palm_horizon_angle} deg", (palm_pos[0] - 30, palm_pos[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            for i, finger_nodes in enumerate(zip(*hand_reordered)):
                tip_node = finger_nodes[0]
                upper_node = finger_nodes[1]
                lower_node = finger_nodes[2]
                base_node = finger_nodes[3]
                # Palm Yellow
                cv2.circle(frame, (int(hand_landmarks[0].x * w), int(hand_landmarks[0].y * h)), 10, palm_color, -1)
                # Knuckles Yellow
                cv2.circle(frame, (int(base_node.x * w), int(base_node.y * h)), 10, knuckle_color, -1)
                cv2.line(frame, (int(base_node.x * w), int(base_node.y * h)), (int(hand_landmarks[0].x * w), int(hand_landmarks[0].y * h)), mathhelpers.average_bgr(knuckle_color, palm_color), 2)
                renderinghelpers.draw_line_label(frame, hand_landmarks[0], base_node, w, h, f"{mathhelpers.distance(hand_landmarks[0], base_node)}")
                renderinghelpers.draw_node_angle_label(frame, base_node, hand_landmarks[0], lower_node, w, h, offset=(-30, -14))
                # Lower joints Green
                cv2.circle(frame, (int(lower_node.x * w), int(lower_node.y * h)), 10, lower_joint_color, -1)
                cv2.line(frame, (int(lower_node.x * w), int(lower_node.y * h)), (int(base_node.x * w), int(base_node.y * h)), mathhelpers.average_bgr(lower_joint_color, knuckle_color), 2)
                renderinghelpers.draw_line_label(frame, base_node, lower_node, w, h, f"{mathhelpers.distance(base_node, lower_node)}")
                renderinghelpers.draw_node_angle_label(frame, lower_node, base_node, upper_node, w, h, offset=(10, -10))
                # Upper joints Cyan
                cv2.circle(frame, (int(upper_node.x * w), int(upper_node.y * h)), 10, upper_joint_color, -1)
                cv2.line(frame, (int(upper_node.x * w), int(upper_node.y * h)), (int(lower_node.x * w), int(lower_node.y * h)), mathhelpers.average_bgr(upper_joint_color, lower_joint_color), 2)
                renderinghelpers.draw_line_label(frame, lower_node, upper_node, w, h, f"{mathhelpers.distance(lower_node, upper_node)}")
                renderinghelpers.draw_node_angle_label(frame, upper_node, lower_node, tip_node, w, h, offset=(10, 14))
                # Fingertips Pink
                cv2.circle(frame, (int(tip_node.x * w), int(tip_node.y * h)), 10, fingertip_color, -1)
                cv2.line(frame, (int(tip_node.x * w), int(tip_node.y * h)), (int(upper_node.x * w), int(upper_node.y * h)), mathhelpers.average_bgr(fingertip_color, upper_joint_color), 2)
                renderinghelpers.draw_line_label(frame, upper_node, tip_node, w, h, f"{mathhelpers.distance(upper_node, tip_node)}")
            # Inter-finger lines between adjacent nodes in each set
            renderinghelpers.draw_adjacent_node_lines(frame, hand_reordered[3], hand_landmarks[0], hand_reordered[3], w, h, knuckle_color, skip_first_pair=True)
            renderinghelpers.draw_adjacent_node_lines(frame, hand_reordered[2], hand_landmarks[0], hand_reordered[3], w, h, lower_joint_color, skip_first_pair=True)
            renderinghelpers.draw_adjacent_node_lines(frame, hand_reordered[1], hand_landmarks[0], hand_reordered[3], w, h, upper_joint_color, skip_first_pair=True)
            renderinghelpers.draw_adjacent_node_lines(frame, hand_reordered[0], hand_landmarks[0], hand_reordered[3], w, h, fingertip_color, show_label=True)

    # Face tracking
    face_results = face_detector.detect(mp_image)
    if face_results.face_landmarks and len(hand_results.hand_landmarks) <= 0:
        for face_landmarks in face_results.face_landmarks:
            for landmark in face_landmarks:
                # Circles on each mesh point
                cv2.circle(frame, (int(landmark.x * w), int(landmark.y * h)), 2, (0, 0, 255), -1)
                # Index
                cv2.putText(frame, str(face_landmarks.index(landmark)), (int(landmark.x * w), int(landmark.y * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        # Left Eyebrow
        cv2.polylines(frame,
                      [np.array([(int(face_landmarks[i].x * w), int(face_landmarks[i].y * h)) for i in [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]], dtype=np.int32)],
                      isClosed=True, color=(255, 0, 0), thickness=2)
        # Right Eyebrow
        cv2.polylines(frame,
                      [np.array([(int(face_landmarks[i].x * w), int(face_landmarks[i].y * h)) for i in [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]], dtype=np.int32)],
                      isClosed=True, color=(255, 0, 0), thickness=2)

    cv2.putText(frame, "Press 'q' to quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Hands detected: {len(hand_results.hand_landmarks)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Faces detected: {len(face_results.face_landmarks)}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)

    cv2.imshow("Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()