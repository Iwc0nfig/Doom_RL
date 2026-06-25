"""
Action interface: explored categorical heads + deterministic aim -> 8 ViZDoom buttons.

Button order matches DoomEnv._build_game's set_available_buttons:
    0 ATTACK   1 USE   2 MOVE_FORWARD   3 MOVE_BACKWARD
    4 MOVE_LEFT   5 MOVE_RIGHT   6 TURN_LEFT_RIGHT_DELTA   7 SPEED

A step's action row has NUM_ACTION_COLS columns: the NUM_HEADS PPO-explored heads
(index 0 is the no-op on every head — the zero start-token fed to the brain at
episode boundaries therefore means "did nothing, reward 0") followed by one
DETERMINISTIC aim column.

    Explored heads (sampled, contribute to the PPO log-prob/entropy):
        0 move      {noop, forward, backward}     -> buttons 2 / 3
        1 strafe    {noop, left, right}           -> buttons 4 / 5
        2 nav_turn  5 coarse angles for movement   -> button 6 (when mode = navigate)
        3 mode      {navigate, aim_hold, aim_fire} -> selects turn source + fire
        4 misc      {noop, use}                   -> button 1

    Deterministic column (argmax of the saliency-fused aim logits, NOT sampled,
    NOT in the PPO log-prob/entropy — trained by advantage-weighted CE):
        5 aim       31 fine angles for shooting    -> button 6 (when mode = aim_*)

The `mode` head is the single gate for turning and shooting, and it makes the
"navigate while firing" combination unrepresentable by construction:
    navigate  -> coarse nav turn drives button 6, no fire
    aim_hold  -> fine deterministic aim turn drives button 6, no fire
    aim_fire  -> fine deterministic aim turn drives button 6, ATTACK fired
So firing is only ever possible while the deterministic aim turn is in control —
there is no action that fires while the coarse nav turn is steering.

SPEED (button 7) is not a policy choice — it is forced on every step, so the agent
always sprints.

Turn deltas are degrees per *action*. make_action repeats the same button row on
each of the `frame_skip` tics, so heads_to_buttons emits the delta divided by
frame_skip (degrees per tic).
"""

import numpy as np

NUM_VIZDOOM_BUTTONS = 8

# PPO-explored heads (sampled; summed log-prob/entropy feed the policy loss).
NUM_HEADS = 5
HEAD_SIZES: tuple[int, ...] = (3, 3, 5, 3, 2)
HEAD_NAMES: tuple[str, ...] = ("move", "strafe", "nav_turn", "mode", "misc")

NAV_TURN_IDX = HEAD_NAMES.index("nav_turn")
MODE_IDX = HEAD_NAMES.index("mode")
MISC_IDX = HEAD_NAMES.index("misc")

# mode head values.
MODE_NAVIGATE = 0   # coarse nav turn, no fire
MODE_AIM_HOLD = 1   # deterministic aim turn, no fire
MODE_AIM_FIRE = 2   # deterministic aim turn + fire
# "engaged" = the aim turn is in control (aim_hold or aim_fire); the steps the
# deterministic aim is trained on (advantage-weighted CE in train/ppo.py).
MODE_ENGAGE_MIN = MODE_AIM_HOLD

# Deterministic aim head: fine turn bins chosen by argmax, appended as the last
# action column. Its size is NOT in HEAD_SIZES (it is not an explored head).
AIM_BINS = 31

# Full per-step action row = explored heads followed by the aim column. This is
# the width threaded through act()/evaluate(), stored in the buffer, and embedded
# in the readout token (one Embedding per column, prev-aim included).
ACTION_COL_SIZES: tuple[int, ...] = HEAD_SIZES + (AIM_BINS,)
NUM_ACTION_COLS = len(ACTION_COL_SIZES)
AIM_COL = NUM_HEADS  # index of the aim column in an action row

# Coarse navigation turn: a few wide angles for moving around the map. Symmetric
# with a centre (0 deg) no-turn; explored stochastically by the nav_turn head.
NAV_TURN_BINS_DEG: tuple[float, ...] = (-25.0, -5.0, 0.0, 5.0, 25.0)
assert len(NAV_TURN_BINS_DEG) == HEAD_SIZES[NAV_TURN_IDX]

# Fine aim turn: index 0 is the dedicated no-turn (0 deg) choice; indices 1..30
# are the 30 signed turn angles laid out MONOTONICALLY by signed angle
# (-45,-42,...,-3, +3,...,+45) in AIM_TURN_STEP_DEG steps. There is deliberately
# no 0 deg among 1..30 — "do not turn" is the separate index-0.
AIM_TURN_STEP_DEG = 3.0
AIM_TURN_MAX_DEG = 45.0
_AIM_PER_SIDE = round(AIM_TURN_MAX_DEG / AIM_TURN_STEP_DEG)  # 15 angles each direction
AIM_TURN_BINS_DEG: tuple[float, ...] = (
    (0.0,)
    + tuple(-AIM_TURN_STEP_DEG * i for i in range(_AIM_PER_SIDE, 0, -1))  # -45..-3
    + tuple(AIM_TURN_STEP_DEG * i for i in range(1, _AIM_PER_SIDE + 1))   # +3..+45
)
assert len(AIM_TURN_BINS_DEG) == AIM_BINS

# Per-head lookup rows over the 8 buttons. The flag heads touch disjoint columns,
# so mapping a batch of head choices is table lookups and a sum; the turn delta
# (button 6) and ATTACK (button 0) are selected by the mode gate.
_MOVE = np.zeros((HEAD_SIZES[0], NUM_VIZDOOM_BUTTONS), dtype=np.float32)
_MOVE[1, 2] = 1.0  # forward
_MOVE[2, 3] = 1.0  # backward

_STRAFE = np.zeros((HEAD_SIZES[1], NUM_VIZDOOM_BUTTONS), dtype=np.float32)
_STRAFE[1, 4] = 1.0  # left
_STRAFE[2, 5] = 1.0  # right

_MISC = np.zeros((HEAD_SIZES[MISC_IDX], NUM_VIZDOOM_BUTTONS), dtype=np.float32)
_MISC[1, 1] = 1.0  # use

_NAV_TURN = np.asarray(NAV_TURN_BINS_DEG, dtype=np.float32)
_AIM_TURN = np.asarray(AIM_TURN_BINS_DEG, dtype=np.float32)


def heads_to_buttons(action_rows: np.ndarray, frame_skip: int) -> np.ndarray:
    """Map (N, NUM_ACTION_COLS) integer action rows to (N, 8) float32 button rows.

    float32 is load-bearing: slot 6 carries the turn delta in degrees per tic;
    the remaining slots are 0/1 flags ViZDoom reads as booleans. The mode gate
    picks the turn source (aim turn when engaged, else nav turn) and whether to
    fire (only mode = aim_fire), so firing while the nav turn steers is
    impossible by construction.
    """
    a = np.asarray(action_rows)
    buttons = _MOVE[a[:, 0]] + _STRAFE[a[:, 1]] + _MISC[a[:, MISC_IDX]]
    mode = a[:, MODE_IDX]
    engaged = mode >= MODE_ENGAGE_MIN
    delta = np.where(engaged, _AIM_TURN[a[:, AIM_COL]], _NAV_TURN[a[:, NAV_TURN_IDX]])
    buttons[:, 6] = delta / frame_skip
    buttons[:, 0] = (mode == MODE_AIM_FIRE).astype(np.float32)  # ATTACK
    buttons[:, 7] = 1.0  # SPEED forced on — the agent always sprints
    return buttons
