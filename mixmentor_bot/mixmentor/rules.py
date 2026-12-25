"""One place for the transition rules. Used by the planner AND the validator,
so the plan generator and the checker cannot drift apart."""
BPM_RANGE = (120, 128)          # system scope: 4/4 house / tech house
MAX_STRETCH_PCT = 6.0           # incoming track only, one constant ratio
ALLOWED_LENGTHS = (8, 16, 32)   # bars
PHRASE = 8                      # transitions start on an 8-bar phrase boundary
STEMS = ("drums", "bass", "other", "vocals")
HARMONIC = ("bass", "other", "vocals")
