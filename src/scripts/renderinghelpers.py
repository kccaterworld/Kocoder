import cv2
import numpy as np
import mathhelpers

def draw_node_angle_label(frame, node, point1, point2, width, height, offset=(8, -8), color=(255, 255, 255)):
    angle_value = mathhelpers.node_angle(point1, node, point2)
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
    text_position = mathhelpers.midpoint(point1, point2, width, height)
    label_angle = mathhelpers.normalize_text_angle(mathhelpers.angle(point1, point2) * -1)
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
        pair_threshold = mathhelpers.distance(palm, knuckles[i]) ** 0.5
        pair_distance = mathhelpers.distance(left_node, right_node)
        cv2.line(
            frame,
            (int(left_node.x * width), int(left_node.y * height)),
            (int(right_node.x * width), int(right_node.y * height)),
            mathhelpers.average_bgr(node_color, node_color),
            2,
        )
        if show_label:
            draw_line_label(frame, left_node, right_node, width, height, f"{pair_distance}")
