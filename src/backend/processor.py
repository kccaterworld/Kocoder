import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def distance(point1, point2):
    return round(((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2) ** 0.5, 2)

def midpoint(point1, point2, width, height):
    return (int(((point1.x + point2.x) / 2) * width), int(((point1.y + point2.y) / 2) * height))

def angle(point1, point2):
    return round(np.arctan2(point2.y - point1.y, point2.x - point1.x) * 180 / np.pi, 2)

def normalize_text_angle(angle_degrees):
    if angle_degrees > 90:
        return angle_degrees - 180
    if angle_degrees < -90:
        return angle_degrees + 180
    return angle_degrees

def average_bgr(color1, color2):
    return tuple((channel1 + channel2) // 2 for channel1, channel2 in zip(color1, color2))

def node_angle(point1, node, point2):
    vec1 = np.array([point1.x - node.x, point1.y - node.y], dtype=np.float32)
    vec2 = np.array([point2.x - node.x, point2.y - node.y], dtype=np.float32)
    denominator = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    if denominator == 0:
        return 0.0
    cosine = float(np.clip(np.dot(vec1, vec2) / denominator, -1.0, 1.0))
    return round(float(np.degrees(np.arccos(cosine))), 1)

def horizon_angle(point1, point2):
    line_angle = abs(angle(point1, point2))
    if line_angle > 90:
        line_angle = 180 - line_angle
    return round(line_angle, 1)

def draw_node_angle_label(frame, node, point1, point2, width, height, offset=(8, -8), color=(255, 255, 255)):
    angle_value = node_angle(point1, node, point2)
    node_position = (int(node.x * width) + offset[0], int(node.y * height) + offset[1])
    cv2.putText(frame, f"{angle_value}", node_position, cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

def draw_rotated_text(frame, text, position, angle_degrees, font=cv2.FONT_HERSHEY_SIMPLEX,
                      font_scale=1, color=(255, 255, 255), thickness=1):
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    padding = 8
    base_width = text_width + padding * 2
    base_height = text_height + baseline + padding * 2

    radians = np.deg2rad(abs(angle_degrees))
    sin_angle = abs(np.sin(radians))
    cos_angle = abs(np.cos(radians))
    canvas_width = int(np.ceil(base_height * sin_angle + base_width * cos_angle))
    canvas_height = int(np.ceil(base_height * cos_angle + base_width * sin_angle))
    canvas_width = max(canvas_width, base_width)
    canvas_height = max(canvas_height, base_height)

    text_canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    text_x = (canvas_width - text_width) // 2
    text_y = (canvas_height + text_height) // 2 - baseline // 2
    cv2.putText(text_canvas, text, (text_x, text_y), font, font_scale, color, thickness, cv2.LINE_AA)

    rotation_center = (canvas_width // 2, canvas_height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(rotation_center, angle_degrees, 1.0)
    rotated_canvas = cv2.warpAffine(text_canvas, rotation_matrix, (canvas_width, canvas_height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    x, y = position
    top_left_x = int(x - canvas_width / 2)
    top_left_y = int(y - canvas_height / 2)

    frame_height, frame_width = frame.shape[:2]
    x1 = max(0, top_left_x)
    y1 = max(0, top_left_y)
    x2 = min(frame_width, top_left_x + canvas_width)
    y2 = min(frame_height, top_left_y + canvas_height)

    if x1 >= x2 or y1 >= y2:
        return

    src_x1 = x1 - top_left_x
    src_y1 = y1 - top_left_y
    src_x2 = src_x1 + (x2 - x1)
    src_y2 = src_y1 + (y2 - y1)

    overlay = rotated_canvas[src_y1:src_y2, src_x1:src_x2]
    mask = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    background = frame[y1:y2, x1:x2]
    background[mask > 0] = overlay[mask > 0]

def draw_line_label(frame, point1, point2, width, height, label, font_scale=0.5, color=(255, 255, 255), thickness=1, y_offset=-10):
    text_position = midpoint(point1, point2, width, height)
    label_angle = normalize_text_angle(angle(point1, point2) * -1)
    draw_rotated_text(
        frame,
        f"{label}@{round(label_angle,1)}",
        (text_position[0], text_position[1] + y_offset),
        label_angle,
        font_scale=font_scale,
        color=color,
        thickness=thickness,
    )

def draw_adjacent_node_lines(frame, nodes, palm, knuckles, width, height, node_color, skip_first_pair=False, show_label=False):
    for i, (left_node, right_node) in enumerate(zip(nodes, nodes[1:])):
        if skip_first_pair and i == 0:
            continue
        pair_threshold = distance(palm, knuckles[i]) ** 0.5
        pair_distance = distance(left_node, right_node)
        cv2.line(
            frame,
            (int(left_node.x * width), int(left_node.y * height)),
            (int(right_node.x * width), int(right_node.y * height)),
            average_bgr(node_color, node_color),
            2,
        )
        if show_label:
            draw_line_label(frame, left_node, right_node, width, height, f"{pair_distance}")

hand_base_options = python.BaseOptions(model_asset_path="assets/hand_landmarker.task")
hand_options = vision.HandLandmarkerOptions(base_options=hand_base_options,
                                         num_hands=2,
                                         min_hand_detection_confidence=0.7,
                                         min_hand_presence_confidence=0.7,
                                         min_tracking_confidence=0.7)
hand_detector = vision.HandLandmarker.create_from_options(hand_options)


cap = cv2.VideoCapture(0)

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

            palm_horizon_angle = horizon_angle(hand_landmarks[0], hand_reordered[3][2])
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
                cv2.line(frame, (int(base_node.x * w), int(base_node.y * h)), (int(hand_landmarks[0].x * w), int(hand_landmarks[0].y * h)), average_bgr(knuckle_color, palm_color), 2)
                draw_line_label(frame, hand_landmarks[0], base_node, w, h, f"{distance(hand_landmarks[0], base_node)}")
                draw_node_angle_label(frame, base_node, hand_landmarks[0], lower_node, w, h, offset=(-30, -14))
                # Lower joints Green
                cv2.circle(frame, (int(lower_node.x * w), int(lower_node.y * h)), 10, lower_joint_color, -1)
                cv2.line(frame, (int(lower_node.x * w), int(lower_node.y * h)), (int(base_node.x * w), int(base_node.y * h)), average_bgr(lower_joint_color, knuckle_color), 2)
                draw_line_label(frame, base_node, lower_node, w, h, f"{distance(base_node, lower_node)}")
                draw_node_angle_label(frame, lower_node, base_node, upper_node, w, h, offset=(10, -10))
                # Upper joints Cyan
                cv2.circle(frame, (int(upper_node.x * w), int(upper_node.y * h)), 10, upper_joint_color, -1)
                cv2.line(frame, (int(upper_node.x * w), int(upper_node.y * h)), (int(lower_node.x * w), int(lower_node.y * h)), average_bgr(upper_joint_color, lower_joint_color), 2)
                draw_line_label(frame, lower_node, upper_node, w, h, f"{distance(lower_node, upper_node)}")
                draw_node_angle_label(frame, upper_node, lower_node, tip_node, w, h, offset=(10, 14))
                # Fingertips Pink
                cv2.circle(frame, (int(tip_node.x * w), int(tip_node.y * h)), 10, fingertip_color, -1)
                cv2.line(frame, (int(tip_node.x * w), int(tip_node.y * h)), (int(upper_node.x * w), int(upper_node.y * h)), average_bgr(fingertip_color, upper_joint_color), 2)
                draw_line_label(frame, upper_node, tip_node, w, h, f"{distance(upper_node, tip_node)}")
            # Inter-finger lines between adjacent nodes in each set
            draw_adjacent_node_lines(frame, hand_reordered[3], hand_landmarks[0], hand_reordered[3], w, h, knuckle_color, skip_first_pair=True)
            draw_adjacent_node_lines(frame, hand_reordered[2], hand_landmarks[0], hand_reordered[3], w, h, lower_joint_color, skip_first_pair=True)
            draw_adjacent_node_lines(frame, hand_reordered[1], hand_landmarks[0], hand_reordered[3], w, h, upper_joint_color, skip_first_pair=True)
            draw_adjacent_node_lines(frame, hand_reordered[0], hand_landmarks[0], hand_reordered[3], w, h, fingertip_color, show_label=True)


    cv2.imshow("Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()