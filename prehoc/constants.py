"""Locked reference numbers for the Phase-0 pre-hoc analysis.

Source: docs/SSOT.md ("Qwen4 reference facts", fixed inputs in task brief)
plus the locked V1 quant Q4_K_S GGUF tensor metadata for expert bytes.
Model inputs here are not throughput measurements.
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

# Expert RAM bytes measured from the locked V1 quant Q4_K_S GGUF tensor metadata
# (Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf, block_count 41).
# The 40 main MoE layers blk.0..blk.39 each carry 3 expert tensors
# (ffn_gate_exps, ffn_up_exps [2048,512,256], ffn_down_exps [512,2048,256];
# last dim = 256 experts); blk.40 is the MTP layer and is excluded.
# Per-layer expert bytes: min 318,767,104, max 452,984,832, mean 423,624,704.
# Mean per-expert bytes = 423,624,704 / 256 = 1,654,784 B.
# Per-expert range: 1,245,184 B (blk.0: gate 344,064 + up 344,064 + down 557,056)
# .. 1,769,472 B. IQ quants are deferred to V2.
DEFAULT_EXPERT_BYTES = 1_654_784
EXPERT_BYTES_IS_ESTIMATE = False
EXPERT_BYTES_NOTE = (
    "measured from Q4_K_S GGUF tensor metadata: mean over the 40 main MoE layers, "
    "1,245,184-1,769,472 B/expert range, 256 experts/layer, 3 expert tensors/layer; "
    "IQ quants deferred to V2"
)

# Reference sweep grid (task brief)
SWEEP_K = (16, 32, 64)
SWEEP_B = (4, 8, 16, 32)
SWEEP_M = (1, 4, 8, 16, 40)
SWEEP_CONSTRUCTIONS = ("cyclic", "greedy_pair", "greedy_triple", "random")

# Size of a full un-duplicated routed-expert set across all layers (bytes at default).
TOTAL_BASE_EXPERT_COPIES = NUM_LAYERS * NUM_EXPERTS
TOTAL_BASE_EXPERT_BYTES = TOTAL_BASE_EXPERT_COPIES * DEFAULT_EXPERT_BYTES
