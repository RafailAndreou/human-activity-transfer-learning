ACTION_NAMES = [
    "bow", "brushing hair", "brushing teeth", "check time (from watch)",
    "cheer up", "clapping", "cross hands in front (say stop)", "drink water",
    "drop", "eat meal/snack", "falling", "giving something to other person",
    "hand waving", "handshaking", "hopping (one foot jumping)",
    "hugging other person", "jump up", "kicking other person",
    "kicking something", "make a phone call/answer phone",
    "pat on back of other person", "pickup", "playing with phone/tablet",
    "point finger at the other person", "pointing to something with finger",
    "punching/slapping other person", "pushing other person",
    "put on a hat/cap", "put something inside pocket", "reading",
    "rub two hands together", "salute", "sitting down", "standing up",
    "take off a hat/cap", "take off glasses", "take off jacket",
    "take out something from pocket", "taking a selfie", "tear up paper",
    "throw", "touch back (backache)", "touch chest (stomachache/heart pain)",
    "touch head (headache)", "touch neck (neckache)", "typing on a keyboard",
    "use a fan (with hand or paper)/feeling warm", "wear jacket",
    "wear on glasses", "wipe face", "writing",
]

# MediaPipe Pose connections, zero-based.
MEDIAPIPE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19),
    (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20),
    (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25),
    (25, 27), (27, 29), (27, 31), (29, 31), (24, 26), (26, 28),
    (28, 30), (28, 32), (30, 32),
]

# Kinect/PKU body connections. Finger-tip/thumb branches are intentionally omitted.
PKU_CONNECTIONS = [
    (0, 1), (1, 20), (20, 2), (2, 3),
    (20, 4), (4, 5), (5, 6), (6, 7),
    (20, 8), (8, 9), (9, 10), (10, 11),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
]

