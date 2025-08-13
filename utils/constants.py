"""
Constants and configuration.
"""

BUDGET = 100.0

# FPL element_type -> position name
POSITION_MAP = {
    1: "GK",
    2: "DEF",
    3: "MID",
    4: "FWD",
}

# FPL player status codes -> human text
STATUS_MAP = {
    "a": "Available",
    "d": "Doubtful",
    "i": "Injured",
    "n": "Unavailable",
    "s": "Suspended",
    "u": "Unknown",
}

# Keep the list if you want, but POSITION_MAP is what we’ll use.
POSITIONS = ['GK', 'DEF', 'MID', 'FWD']
