"""Shared constants for KSP data generation (KSP v4 section d).

Every number here that describes the simulator is a robosuite/LIBERO default
that the server generator re-reads from the live controller and records in the
raw HDF5 attributes (``ksp_controller``). Pure-numpy code uses these defaults;
server code asserts they agree with the live controller before generating.
"""

CONTROL_HZ = 20  # LIBERO control_freq used by upstream generate_demonstrations.py

# robosuite OSC_POSE default controller config (controllers/config/osc_pose.json):
#   input_max = 1, input_min = -1,
#   output_max = [0.05, 0.05, 0.05, 0.5, 0.5, 0.5], output_min = -output_max.
# The controller CLIPS each action component to [-1, 1] and scales it, so one
# action unit = 0.05 m of position set-point offset per control step (= 1.0 m/s
# nominal at 20 Hz) and 0.5 rad of orientation set-point offset per step.
# These are COMMANDED set-point offsets; achieved end-effector motion lags them
# (impedance kp=150, critically damped) and must be measured from ee_pos.
OSC_POS_SCALE_M = 0.05
OSC_ROT_SCALE_RAD = 0.5
ACTION_CLIP = 1.0

# create_dataset.py drops the first 5 recorded steps ("force sensor not stable").
CAP_INDEX = 5

# Data kinds and their demo-key offsets. Demo keys stay ``demo_<int>`` (several
# LIBERO tools parse int(name[5:])) and never collide with natural demo_0..demo_N
# of the same task, so episode_uid = task_uid + '::' + demo_key stays unique.
KIND_EC_P1 = "ec_p1_grasp_slip"
KIND_EC_P3 = "ec_p3_transport_drop"
KIND_B2 = "b2_detour"
KIND_NATURAL = "natural"
DEMO_KEY_OFFSET = {KIND_EC_P1: 100000, KIND_EC_P3: 110000, KIND_B2: 200000}

# Manifest / HDF5 flags (defined here, consumed by the dataset; see README).
FLAG_EC = "is_task_error_correction"   # query-only; never a prompt
FLAG_PROMPT_ONLY = "prompt_only"        # prompt-pool only; never a query
FLAG_KIND = "ksp_data_kind"

RAW_SCHEMA = "ksp-generated-raw-1"
CANONICAL_SCHEMA = "ksp-generated-canonical-1"
TIME_EVIDENCE_TYPE = "ksp_generated_post_action_v1"
FEASIBILITY_SCHEMA = "ksp-action-feasibility-1"

ACTION_HORIZON = 16  # BPP diffusion action horizon used for the (B, 16) batch mask
