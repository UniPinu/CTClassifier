# Experiment 1: what the results say

Numbers: [SUMMARY.md](SUMMARY.md) (generated). Validation only; 3 seeds per width; both widths trained with the same recipe
(120 epochs, last epoch kept), so the difference is the width alone.

**Stage 1 gets worse when it is narrower, consistently.** 8-16-32-64 (73k weights, a quarter of the current 291k)
reaches val AUC 0.943 ± 0.002 (mean of the last 10 epochs) vs 0.958 ± 0.001 for the current 16-32-64-128:
−0.015, with every narrow run below every current-width run (0.940–0.944 vs 0.958–0.959). On the track windows
the gap is larger one year early (Stage 1 0.888 vs 0.925) than at the anchor (0.957 vs 0.971), where lesions are
larger and easier. The hypothesis "within ±0.01, capacity is not the bottleneck" is **not supported**: the current
width is worth keeping, and a wider network might still gain a little (not tested).

**The tracker still adds nothing, with either width.** gru − gru_repeat has a CI that includes 0 in all 18
encoder × setting combinations (−0.012 to +0.015). The GRU never beats the MLP on [e_new, e_new − e_prev]
(mlp_diff) or the concatenation (mlp_concat) measurably, and it never measurably beats Stage 1. The
hypothesis "history gain stays ≈ 0" **holds**. The trained GRU is still order-sensitive (gru@reversed lower),
as with stage1_final.pt, without that helping accuracy.

**Side result.** The current architecture retrained with a fixed recipe (last epoch, no selection) gives
0.957 ± 0.003 at the last epoch, close to stage1_final.pt (best epoch 0.962, last 10 0.952). Single Stage 1
runs vary by about ±0.003 (current width) to ±0.010 (narrow) at the last epoch.

Runtime on an RTX 4090: 21 min (current) and 17 min (narrow) per training run, ~2.7 h for everything.
`step5_width.py` keeps its DataLoader workers alive between epochs; with `step3_train.py`'s per-epoch workers an
epoch took 32 s instead of 10 s on Windows.
