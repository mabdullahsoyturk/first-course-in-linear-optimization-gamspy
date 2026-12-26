"""Made-up project for the task scheduling exercises: durations and the tasks that must be completed before."""

DURATION = {"start": 0, "design": 6, "permits": 9, "order": 4, "foundation": 5, "frame": 8, "roof": 3, "wiring": 4}
DURATION |= {"walls": 5, "inspection": 1}
PREDECESSORS = {
    "design": ["start"],
    "permits": ["design"],
    "order": ["design"],
    "foundation": ["permits"],
    "frame": ["foundation", "order"],
    "roof": ["frame"],
    "wiring": ["frame"],
    "walls": ["roof", "wiring"],
    "inspection": ["wiring", "roof"],
    "end": ["walls", "inspection"],
}
