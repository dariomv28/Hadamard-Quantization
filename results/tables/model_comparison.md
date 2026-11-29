# End-to-End 4-Bit PTQ Model Comparison (`Fashion-MNIST`, 10,000 Test Images)

Comparison of FP32 baseline vs. 4-bit weight-only (`W4`) and 4-bit weight+activation (`W4A4`) quantization without and with orthogonal Hadamard rotation.

| alpha | mode          | method             | test_acc_pct | acc_drop_pct | logit_mse | logit_cos_sim |
| ----- | ------------- | ------------------ | ------------ | ------------ | --------- | ------------- |
|     1 |          fp32 |      FP32 Baseline |      89.9100 |       0.0000 |    0.0000 |        1.0000 |
|     1 |            w4 |   W4 (No Rotation) |      89.4100 |       0.5000 |    0.3402 |        0.9979 |
|     1 |   w4_hadamard |      W4 + Hadamard |      89.1300 |       0.7800 |    0.6644 |        0.9965 |
|     1 |          w4a4 | W4A4 (No Rotation) |      89.5200 |       0.3900 |    0.7104 |        0.9969 |
|     1 | w4a4_hadamard |    W4A4 + Hadamard |      88.5900 |       1.3200 |    1.0851 |        0.9946 |
|    10 |          fp32 |      FP32 Baseline |      89.9100 |       0.0000 |    0.0000 |        1.0000 |
|    10 |            w4 |   W4 (No Rotation) |      58.6500 |      31.2600 |   53.8643 |        0.8094 |
|    10 |   w4_hadamard |      W4 + Hadamard |      88.8700 |       1.0400 |    0.6933 |        0.9959 |
|    10 |          w4a4 | W4A4 (No Rotation) |      55.4700 |      34.4400 |   54.6033 |        0.7714 |
|    10 | w4a4_hadamard |    W4A4 + Hadamard |      88.3500 |       1.5600 |    1.2284 |        0.9933 |
