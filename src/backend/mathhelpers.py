import numpy as np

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