# Decision guide status

22 December 2026.

The guide gives conditional advice for one-GPU SDPA versus two-GPU Ulysses on the measured Kaggle host. It does not rank the four distributed methods.

The rendered guide is `reports/decision_guide.pdf`. It cites the 22 December Colab and Kaggle archives. Ring Attention, DistFlashAttn, and USP have no GPU timings. Ulysses has FP16 timings on two Tesla T4s only.
