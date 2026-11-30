# EDM - GPU Experiments

Comparison of affine-conditioned diffusion models trained on FashionMNIST.

## 1. Experimental protocol


| Setting | Value |
|---|---|
| Dataset | FashionMNIST |
| Architecture | Affine-conditioned model |
| Epochs | 20 |
| Training batch size | 32 |
| Optimizer | Adam |
| Training seed | 42 |
| Split seed | 42 |
| Residual blocks | 3 |
| Conditioning channels | 32 |
| Evaluation images | 1000 |
| Sampling steps | 50 |
| Sampling method | Euler |
| FID features | 2048 |

## 2. Best configurations

### Best model according to FID

| Parameter / metric   | Value                                   |
|:---------------------|:----------------------------------------|
| run                  | results_gpu/width64/affine_lr0.001_ep20 |
| variant              | affine                                  |
| epochs               | 20                                      |
| batch_size           | 32                                      |
| learning_rate        | 0.001                                   |
| seed                 | 42                                      |
| split_seed           | 42                                      |
| zero_init            | False                                   |
| nb_channels          | 64                                      |
| num_blocks           | 3                                       |
| cond_channels        | 32                                      |
| best_epoch           | 19                                      |
| best_valid_loss      | 0.1640817356586456                      |
| last_train_loss      | 0.1653325717449188                      |
| last_valid_loss      | 0.1655924013137817                      |
| training_seconds     | 899.119789624                           |
| num_parameters       | 248129                                  |
| zero_init_input      | False                                   |
| zero_init_output     | False                                   |
| edm_mse              | 0.1643394548892975                      |
| fid                  | 93.59134002467933                       |
| mse_sigma_0.05       | 0.0006044497375481                      |
| psnr_sigma_0.05_db   | 38.2069979798068                        |
| mse_sigma_0.2        | 0.0049464327940174                      |
| psnr_sigma_0.2_db    | 29.077678785282263                      |
| mse_sigma_0.5        | 0.0171803857155595                      |
| psnr_sigma_0.5_db    | 23.67027081410232                       |
| mse_sigma_1.0        | 0.0422119260313765                      |
| psnr_sigma_1.0_db    | 19.766248228808376                      |
| mse_sigma_5.0        | 0.1981883268053771                      |
| psnr_sigma_5.0_db    | 13.049819201560346                      |

### Best model according to validation loss

| Parameter / metric   | Value                                   |
|:---------------------|:----------------------------------------|
| run                  | results_gpu/width64/affine_lr0.001_ep20 |
| variant              | affine                                  |
| epochs               | 20                                      |
| batch_size           | 32                                      |
| learning_rate        | 0.001                                   |
| seed                 | 42                                      |
| split_seed           | 42                                      |
| zero_init            | False                                   |
| nb_channels          | 64                                      |
| num_blocks           | 3                                       |
| cond_channels        | 32                                      |
| best_epoch           | 19                                      |
| best_valid_loss      | 0.1640817356586456                      |
| last_train_loss      | 0.1653325717449188                      |
| last_valid_loss      | 0.1655924013137817                      |
| training_seconds     | 899.119789624                           |
| num_parameters       | 248129                                  |
| zero_init_input      | False                                   |
| zero_init_output     | False                                   |
| edm_mse              | 0.1643394548892975                      |
| fid                  | 93.59134002467933                       |
| mse_sigma_0.05       | 0.0006044497375481                      |
| psnr_sigma_0.05_db   | 38.2069979798068                        |
| mse_sigma_0.2        | 0.0049464327940174                      |
| psnr_sigma_0.2_db    | 29.077678785282263                      |
| mse_sigma_0.5        | 0.0171803857155595                      |
| psnr_sigma_0.5_db    | 23.67027081410232                       |
| mse_sigma_1.0        | 0.0422119260313765                      |
| psnr_sigma_1.0_db    | 19.766248228808376                      |
| mse_sigma_5.0        | 0.1981883268053771                      |
| psnr_sigma_5.0_db    | 13.049819201560346                      |

**The same configuration achieves the lowest FID and validation loss among the tested models.**

## 3. Learning rate and network width

### Quantitative results

|   Width |     LR | Zero input   | Zero output   |   Parameters |   Best epoch |   Val. loss |   EDM MSE |      FID |   Time (s) |
|--------:|-------:|:-------------|:--------------|-------------:|-------------:|------------:|----------:|---------:|-----------:|
|      64 | 0.001  | False        | False         |       248129 |           19 |    0.164082 |  0.164339 |  93.5913 |     899.12 |
|      64 | 0.0003 | False        | False         |       248129 |           19 |    0.164634 |  0.165183 |  99.5376 |     893.23 |
|      64 | 0.0001 | False        | False         |       248129 |           19 |    0.168946 |  0.169547 | 106.06   |     892.65 |
|      32 | 0.001  | False        | False         |        68769 |           20 |    0.171473 |  0.17221  | 113.582  |     580.98 |
|      32 | 0.0003 | False        | False         |        68769 |           20 |    0.172159 |  0.172914 | 114.224  |     577.52 |
|      32 | 0.0001 | False        | False         |        68769 |           20 |    0.177552 |  0.178539 | 126.894  |     571.18 |
|      64 | 0.003  | False        | False         |       248129 |            7 |    0.178495 |  0.178739 | 138.038  |     921.27 |
|      32 | 0.003  | False        | False         |        68769 |           10 |    0.186438 |  0.188233 | 146.876  |     569.24 |

### Training and validation losses

![Loss curves](comparisons/width32_vs_width64_20261130_081543_186170/losses.png)

### Generated images

![Generated samples](comparisons/width32_vs_width64_20261130_081543_186170/samples.png)

[Complete CSV results](comparisons/width32_vs_width64_20261130_081543_186170/summary.csv)

## 4. Zero-initialization experiments

### Quantitative results

|   Width |    LR | Zero input   | Zero output   |   Parameters |   Best epoch |   Val. loss |   EDM MSE |     FID |   Time (s) |
|--------:|------:|:-------------|:--------------|-------------:|-------------:|------------:|----------:|--------:|-----------:|
|      32 | 0.001 | True         | False         |        68769 |           19 |    0.17046  |  0.170752 | 104.905 |     706.29 |
|      32 | 0.001 | True         | True          |        68769 |           20 |    0.17011  |  0.170594 | 111.641 |     721.59 |
|      32 | 0.001 | False        | False         |        68769 |           20 |    0.171473 |  0.17221  | 113.582 |     580.98 |
|      32 | 0.001 | False        | True          |        68769 |           20 |    0.171584 |  0.172078 | 117.198 |     705.77 |

### Training and validation losses

![Loss curves](comparisons/initializations_20261130_081543_186170/losses.png)

### Generated images

![Generated samples](comparisons/initializations_20261130_081543_186170/samples.png)

[Complete CSV results](comparisons/initializations_20261130_081543_186170/summary.csv)

## 5. Global comparison

### Quantitative results

|   Width |     LR | Zero input   | Zero output   |   Parameters |   Best epoch |   Val. loss |   EDM MSE |      FID |   Time (s) |
|--------:|-------:|:-------------|:--------------|-------------:|-------------:|------------:|----------:|---------:|-----------:|
|      64 | 0.001  | False        | False         |       248129 |           19 |    0.164082 |  0.164339 |  93.5913 |     899.12 |
|      64 | 0.0003 | False        | False         |       248129 |           19 |    0.164634 |  0.165183 |  99.5376 |     893.23 |
|      32 | 0.001  | True         | False         |        68769 |           19 |    0.17046  |  0.170752 | 104.905  |     706.29 |
|      64 | 0.0001 | False        | False         |       248129 |           19 |    0.168946 |  0.169547 | 106.06   |     892.65 |
|      32 | 0.001  | True         | True          |        68769 |           20 |    0.17011  |  0.170594 | 111.641  |     721.59 |
|      32 | 0.001  | False        | False         |        68769 |           20 |    0.171473 |  0.17221  | 113.582  |     580.98 |
|      32 | 0.0003 | False        | False         |        68769 |           20 |    0.172159 |  0.172914 | 114.224  |     577.52 |
|      32 | 0.001  | False        | True          |        68769 |           20 |    0.171584 |  0.172078 | 117.198  |     705.77 |
|      32 | 0.0001 | False        | False         |        68769 |           20 |    0.177552 |  0.178539 | 126.894  |     571.18 |
|      64 | 0.003  | False        | False         |       248129 |            7 |    0.178495 |  0.178739 | 138.038  |     921.27 |
|      32 | 0.003  | False        | False         |        68769 |           10 |    0.186438 |  0.188233 | 146.876  |     569.24 |

### Training and validation losses

![Loss curves](comparisons/global_11_models_20261130_081543_186170/losses.png)

### Generated images

![Generated samples](comparisons/global_11_models_20261130_081543_186170/samples.png)

[Complete CSV results](comparisons/global_11_models_20261130_081543_186170/summary.csv)

## 6. Denoising performance of the best model

|    Sigma |      MSE |   PSNR (dB) |
|---------:|---------:|------------:|
| 0.050000 | 0.000604 |   38.206998 |
| 0.200000 | 0.004946 |   29.077679 |
| 0.500000 | 0.017180 |   23.670271 |
| 1.000000 | 0.042212 |   19.766248 |
| 5.000000 | 0.198188 |   13.049819 |

## 7. Selected checkpoint

`results_gpu/width64/affine_lr0.001_ep20/best.pt`

Model weights are stored locally and excluded from the Git repository.

FID is estimated using 1000 generated and validation images. Results correspond to a single training seed.