# Final Metrics Summary

| Experiment | Backbone | Encoding | Accuracy | Weighted F1 | Macro F1 | Input Sparsity | Spike Sparsity | Spike Density |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SNN Transformer final | SNN Transformer | Poisson rate | 60.9947 | 60.3976 | 60.5205 | 0.6209 | 0.8979 | 0.1021 |
| SNN Transformer 6-channel | SNN Transformer | Poisson rate | 44.9384 | 43.9711 | 43.9538 | 0.6209 | 0.9113 | 0.0887 |
| SResNet1D final | SResNet1D | Poisson rate | 66.8799 | 66.5695 | 66.7052 | 0.6209 | 0.6244 | 0.3756 |
| SResNet1D best | SResNet1D | Hybrid derivative-rate | 69.5026 | 69.1953 | 69.3358 | 0.4705 | 0.6298 | 0.3702 |

## Notes
- The summary keeps only the metrics needed to reproduce the final report discussion.
- Full run logs are excluded from this package.
