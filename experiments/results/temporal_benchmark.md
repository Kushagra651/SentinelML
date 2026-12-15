# Temporal Drift & Delayed-Label Benchmark (OpenML Elec2)

- **Stream evaluated:** 15500 chronological records (31 windows x 500)
- **Label delay:** 2 windows (1000 records)
- **Static Baseline:** Acc `0.6299` | ROC-AUC `0.8424` | ECE `0.3005`
- **SentinelML Adaptive:** Acc `0.7448` | ROC-AUC `0.8487` | ECE `0.1552`
- **Retrain Events:** `29` | **Canary Rollbacks:** `1`