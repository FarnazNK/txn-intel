# Research methodology and design choices

- Reconstruction error: $e(x)=d^{-1}\sum_j(x_j-\hat{x}_j)^2$. A normal-only autoencoder learns a representation of typical transactions; high error is a ranking signal, not a calibrated probability.
- BPR: $-\sum\log\sigma(s_{ui}-s_{uj})$. Pairwise ranking optimizes preference ordering; sampled negatives are not necessarily true negatives.
- Brier score: $N^{-1}\sum_i(p_i-y_i)^2$. Lower is better; class prevalence affects interpretation.
- PSI: $\sum_i(q_i-p_i)\log(q_i/p_i)$. Use smoothed bins for zero frequencies. Drift is not proof of performance degradation.
- Decision cost: $C(t)=c_{FP}FP(t)+c_{FN}FN(t)$. Costs are scenario assumptions, not observed losses. Select thresholds exclusively on validation and freeze before test.
- Average precision emphasizes rare positives; ROC-AUC measures ranking over all thresholds. Calibration and ranking are distinct. Report the prevalence baseline.
- Logistic regression is an interpretable baseline; boosting tests nonlinear effects. The project uses both PyTorch and Keras to demonstrate interoperable artifact lifecycles, not because two frameworks are required for deployment.
- The research script uses only current-transaction features and chronological splits. Bootstrap intervals are conditional on the fitted model and assume independent rows; repeated customer transactions can violate that assumption. A cluster or time-block bootstrap is needed for stronger inference.
- The registry models remain separate experiments. Churn requires a 60-day label embargo, recommendation needs global-time popularity features and cold-start evaluation, and anomaly serving needs consistent historical statistics. No global leakage-free claim.
