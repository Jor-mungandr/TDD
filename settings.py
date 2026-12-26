"""Shared experiment constants. Speeds use m/s and time uses seconds."""

GRID_X, GRID_Y = 6, 4
N_AP = GRID_X * GRID_Y  # includes the main AP (bs)
N_SMALL = N_AP - 1
N_UE = 16
LAYOUT = f"AP{N_AP}_grid{GRID_X}x{GRID_Y}_centerK5"
OBS_PER_UE = 3 + N_AP
STATE_PER_UE = 2 * OBS_PER_UE + 1
ACTION_DIM = 2 * N_AP
DT = 0.04
CMT_GRID_STEP = 0.2
V_MIN = 0.5
V_MAX = 2.0

W = [0.01,0.05,0.10,0.20,0.40,0.60]
TRAIN = list(range(200, 300))
VALID = [601, 612, 623, 634]
TEST = [701, 712, 723, 734, 745]
SEEDS = (422,)