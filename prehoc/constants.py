"""Locked reference numbers for the Phase-0 pre-hoc analysis.

Source: docs/SSOT.md ("Qwen4 reference facts", fixed inputs in task brief).
Everything here is an estimate/model input; nothing is a measured claim.
"""

# Model vector: Qwen4-35B-A3B MoE
NUM_LAYERS = 40
NUM_EXPERTS = 256          # routed experts per layer
TOP_K = 8                  # routed experts per token per layer
SHARED_EXPERTS = 1         # +1 shared expert per layer (bundles do NOT cover it)
HIDDEN = 2048
INTERMEDIATE = 512

# Per-expert parameters: gate_up [2*512, 2048] + down [2048, 512]
EXPERT_PARAMS = 2 * INTERMEDIATE * HIDDEN + HIDDEN * INTERMEDIATE
assert EXPERT_PARAMS == 3_145_728

# Expert RAM bytes is a scalar input parameter. Default = IQ3_XXS ~3.0625 bpw estimate
# (3,145,728 params * 3.0625 bits / 8 ~= 1,204,224 bytes + block overhead -> 1,204,480),
# clearly an ESTIMATE until GGUF tensor metadata confirms the exact byte size.
DEFAULT_EXPERT_BYTES = 1_204_480
EXPERT_BYTES_IS_ESTIMATE = True
EXPERT_BYTES_NOTE = (
    "IQ3_XXS ~3.0625 bpw estimate (1,204,480 B/expert); "
    "replace with GGUF metadata byte size when confirmed"
)

# Reference sweep grid (task brief)
SWEEP_K = (16, 32, 64)
SWEEP_B = (4, 8, 16, 32)
SWEEP_M = (1, 4, 8, 16, 40)
SWEEP_CONSTRUCTIONS = ("cyclic", "greedy_pair", "greedy_triple", "random")

# Size of a full un-duplicated routed-expert set across all layers (bytes at default).
TOTAL_BASE_EXPERT_COPIES = NUM_LAYERS * NUM_EXPERTS
TOTAL_BASE_EXPERT_BYTES = TOTAL_BASE_EXPERT_COPIES * DEFAULT_EXPERT_BYTES
