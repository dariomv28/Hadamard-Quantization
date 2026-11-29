# Per-Layer 4-Bit Quantization Metrics (`SmallMLP` on `Fashion-MNIST`)

Peak magnitude $\max(|v|)$ and relative L2 quantization error across all 10,000 test samples before (`_raw`) and after (`_rot`) orthogonal Hadamard rotation.

| alpha | layer | shape    | rotation          | w_max_raw | w_max_rot | w_rel_err_raw | w_rel_err_rot | act_max_raw | act_max_rot | act_rel_err_raw | act_rel_err_rot |
| ----- | ----- | -------- | ----------------- | --------- | --------- | ------------- | ------------- | ----------- | ----------- | --------------- | --------------- |
|     1 |   fc1 | 784->512 | Block-RHT (49x16) |    0.3536 |    0.5251 |        0.3923 |        0.5670 |      2.0227 |      6.7060 |          0.0710 |          0.1516 |
|     1 |   fc2 | 512->256 |           RHT-512 |    0.2549 |    0.2047 |        0.2517 |        0.2018 |     15.2773 |      9.5113 |          0.1357 |          0.1343 |
|     1 |   fc3 |  256->10 |           RHT-256 |    0.2426 |    0.2199 |        0.1496 |        0.1379 |     17.9206 |     16.7943 |          0.1067 |          0.1207 |
|    10 |   fc1 | 784->512 | Block-RHT (49x16) |    0.3536 |    0.5251 |        0.3923 |        0.5670 |      2.0227 |      6.7060 |          0.0710 |          0.1516 |
|    10 |   fc2 | 512->256 |           RHT-512 |    1.5077 |    0.2604 |        0.7052 |        0.1901 |     63.2161 |     11.0210 |          0.3161 |          0.1248 |
|    10 |   fc3 |  256->10 |           RHT-256 |    0.2426 |    0.2199 |        0.1496 |        0.1379 |     17.9206 |     16.7943 |          0.1067 |          0.1207 |
