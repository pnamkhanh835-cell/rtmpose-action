# Result tables (auto-generated)

### E0_baseline_vs_rtmpose

| name            | family                   | input_size   | bbox   | flip   |       AP |    AP .5 |   AP .75 |   AP (M) |   AP (L) |       AR |   ref_ap |
|:----------------|:-------------------------|:-------------|:-------|:-------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|
| hm_res50_gt     | heatmap (SimpleBaseline) | 256x192      | gt     | True   | 0.736833 | 0.925276 | 0.815221 | 0.707725 | 0.780041 | 0.767979 |    0.718 |
| hm_hrnet_w32_gt | heatmap (HRNet)          | 256x192      | gt     | True   | 0.771064 | 0.935936 | 0.846915 | 0.742993 | 0.811569 | 0.796694 |    0.746 |
| simcc_res50_gt  | SimCC (ResNet-50)        | 256x192      | gt     | True   | 0.739393 | 0.925198 | 0.812762 | 0.714702 | 0.77968  | 0.773347 |    0.721 |
| rtmpose_t_gt    | RTMPose                  | 256x192      | gt     | True   | 0.696669 | 0.905667 | 0.775339 | 0.673426 | 0.738531 | 0.725488 |    0.682 |
| rtmpose_s_gt    | RTMPose                  | 256x192      | gt     | True   | 0.733161 | 0.916807 | 0.808136 | 0.709203 | 0.776202 | 0.76176  |    0.716 |
| rtmpose_m_gt    | RTMPose                  | 256x192      | gt     | True   | 0.766062 | 0.926657 | 0.840183 | 0.73835  | 0.812335 | 0.790948 |    0.746 |
| rtmpose_l_gt    | RTMPose                  | 256x192      | gt     | True   | 0.776907 | 0.936366 | 0.849687 | 0.751856 | 0.824353 | 0.802031 |    0.758 |

### E1_resolution

| name                 | family   | input_size   | bbox   | flip   |       AP |    AP .5 |   AP .75 |   AP (M) |   AP (L) |       AR |   ref_ap |
|:---------------------|:---------|:-------------|:-------|:-------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|
| rtmpose_m_aic_256_gt | RTMPose  | 256x192      | gt     | True   | 0.78026  | 0.936646 | 0.849504 | 0.751992 | 0.824901 | 0.802849 |    0.758 |
| rtmpose_m_aic_384_gt | RTMPose  | 384x288      | gt     | True   | 0.789171 | 0.936466 | 0.851011 | 0.76024  | 0.840885 | 0.813571 |    0.77  |

### E2_flip_test

| name                   | family            | input_size   | bbox   | flip   |       AP |    AP .5 |   AP .75 |   AP (M) |   AP (L) |       AR |   ref_ap |
|:-----------------------|:------------------|:-------------|:-------|:-------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|
| hm_hrnet_w32_gt_noflip | heatmap (HRNet)   | 256x192      | gt     | False  | 0.757834 | 0.926118 | 0.83537  | 0.730945 | 0.804901 | 0.787028 |    0.746 |
| rtmpose_m_gt_noflip    | RTMPose           | 256x192      | gt     | False  | 0.75888  | 0.926206 | 0.829908 | 0.73311  | 0.80447  | 0.785028 |    0.746 |
| simcc_res50_gt_noflip  | SimCC (ResNet-50) | 256x192      | gt     | False  | 0.723766 | 0.914629 | 0.800886 | 0.700878 | 0.764748 | 0.760784 |    0.721 |

### E3_bbox_source

| name             | family          | input_size   | bbox   | flip   |       AP |    AP .5 |   AP .75 |   AP (M) |   AP (L) |       AR |   ref_ap |
|:-----------------|:----------------|:-------------|:-------|:-------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|
| rtmpose_t_det    | RTMPose         | 256x192      | det    | True   | 0.675011 | 0.877685 | 0.750709 | 0.648319 | 0.734111 | 0.719128 |    0.682 |
| rtmpose_m_det    | RTMPose         | 256x192      | det    | True   | 0.743596 | 0.897901 | 0.813441 | 0.709108 | 0.807234 | 0.782446 |    0.746 |
| hm_hrnet_w32_det | heatmap (HRNet) | 256x192      | det    | True   | 0.746208 | 0.905887 | 0.813426 | 0.71272  | 0.808061 | 0.788208 |    0.746 |

### Accuracy vs complexity

| model        | family                   |   params_M |   GFLOPs |   latency_ms_mean |   fps_network |       AP |
|:-------------|:-------------------------|-----------:|---------:|------------------:|--------------:|---------:|
| hm_res50     | heatmap (SimpleBaseline) |      34    |     5.45 |              5.78 |         173.1 | 0.736833 |
| hm_hrnet_w32 | heatmap (HRNet)          |      28.54 |     7.69 |             32.15 |          31.1 | 0.771064 |
| simcc_res50  | SimCC (ResNet-50)        |      36.75 |     5.5  |              6.56 |         152.4 | 0.739393 |
| rtmpose_t    | RTMPose                  |       3.34 |     0.36 |              5.01 |         199.7 | 0.696669 |
| rtmpose_s    | RTMPose                  |       5.47 |     0.68 |              5.31 |         188.2 | 0.733161 |
| rtmpose_m    | RTMPose                  |      13.59 |     1.93 |              7.3  |         137   | 0.766062 |
| rtmpose_l    | RTMPose                  |      27.66 |     4.16 |              9.23 |         108.3 | 0.776907 |

### End-to-end pipeline FPS (skip-frame detection)

| pose      | detector           |   det_interval | device   |   fps |   total_ms |   det_ms_avg |   pose_ms_avg |   kpt_drift_px_vs_interval1 |   frames |
|:----------|:-------------------|---------------:|:---------|------:|-----------:|-------------:|--------------:|----------------------------:|---------:|
| rtmpose_t | rtmdet_nano_person |              1 | cuda:0   |  31.8 |      31.46 |        18.61 |         12.85 |                        0    |      211 |
| rtmpose_t | rtmdet_nano_person |              3 | cuda:0   |  47.6 |      21    |         6.8  |         14.16 |                        2.57 |      211 |
| rtmpose_t | rtmdet_nano_person |              5 | cuda:0   |  57.4 |      17.43 |         3.84 |         13.54 |                        3.12 |      211 |
| rtmpose_s | rtmdet_nano_person |              1 | cuda:0   |  29.9 |      33.43 |        18.79 |         14.64 |                        0    |      211 |
| rtmpose_s | rtmdet_nano_person |              3 | cuda:0   |  42.3 |      23.65 |         7.04 |         16.57 |                        2.1  |      211 |
| rtmpose_s | rtmdet_nano_person |              5 | cuda:0   |  54.7 |      18.27 |         3.75 |         14.47 |                        2.51 |      211 |
| rtmpose_m | rtmdet_nano_person |              1 | cuda:0   |  26.3 |      38.02 |        19.64 |         18.37 |                        0    |      211 |
| rtmpose_m | rtmdet_nano_person |              3 | cuda:0   |  39.1 |      25.6  |         6.76 |         18.79 |                        1.65 |      211 |
| rtmpose_m | rtmdet_nano_person |              5 | cuda:0   |  45.9 |      21.78 |         4.02 |         17.71 |                        1.97 |      211 |

### A1_classifier

| group         | pose_kpts   | model   |   window | feature_set   | filter   | split   |   accuracy |   macro_f1 |   ms_per_window |   n_windows |
|:--------------|:------------|:--------|---------:|:--------------|:---------|:--------|-----------:|-----------:|----------------:|------------:|
| A1_classifier | rtmpose_m   | rules   |       16 | both          | oneeuro  | person  |     0.6572 |     0.6369 |           0.178 |        4629 |
| A1_classifier | rtmpose_m   | rf      |       16 | both          | oneeuro  | person  |     0.8931 |     0.8897 |           0.071 |        4629 |
| A1_classifier | rtmpose_m   | svm     |       16 | both          | oneeuro  | person  |     0.9469 |     0.945  |           0.025 |        4629 |
| A1_classifier | rtmpose_m   | mlp     |       16 | both          | oneeuro  | person  |     0.9544 |     0.953  |           0.004 |        4629 |

### A2_window

| group     | pose_kpts   | model   |   window | feature_set   | filter   | split   |   accuracy |   macro_f1 |   ms_per_window |   n_windows |
|:----------|:------------|:--------|---------:|:--------------|:---------|:--------|-----------:|-----------:|----------------:|------------:|
| A2_window | rtmpose_m   | rf      |        1 | both          | oneeuro  | person  |     0.8913 |     0.8876 |           0.061 |        5004 |
| A2_window | rtmpose_m   | rf      |        8 | both          | oneeuro  | person  |     0.8931 |     0.8894 |           0.067 |        4827 |
| A2_window | rtmpose_m   | rf      |       16 | both          | oneeuro  | person  |     0.8931 |     0.8897 |           0.075 |        4629 |
| A2_window | rtmpose_m   | rf      |       32 | both          | oneeuro  | person  |     0.8876 |     0.8847 |           0.073 |        4233 |

### A2_window_rules

| group           | pose_kpts   | model   |   window | feature_set   | filter   | split   |   accuracy |   macro_f1 |   ms_per_window |   n_windows |
|:----------------|:------------|:--------|---------:|:--------------|:---------|:--------|-----------:|-----------:|----------------:|------------:|
| A2_window_rules | rtmpose_m   | rules   |        1 | both          | oneeuro  | person  |     0.6291 |     0.5783 |           0.099 |        5004 |
| A2_window_rules | rtmpose_m   | rules   |        8 | both          | oneeuro  | person  |     0.629  |     0.5786 |           0.175 |        4827 |
| A2_window_rules | rtmpose_m   | rules   |       16 | both          | oneeuro  | person  |     0.6572 |     0.6369 |           0.174 |        4629 |
| A2_window_rules | rtmpose_m   | rules   |       32 | both          | oneeuro  | person  |     0.7394 |     0.7463 |           0.161 |        4233 |

### A3_features

| group       | pose_kpts   | model   |   window | feature_set   | filter   | split   |   accuracy |   macro_f1 |   ms_per_window |   n_windows |
|:------------|:------------|:--------|---------:|:--------------|:---------|:--------|-----------:|-----------:|----------------:|------------:|
| A3_features | rtmpose_m   | rf      |       16 | angles        | oneeuro  | person  |     0.9259 |     0.9249 |           0.07  |        4629 |
| A3_features | rtmpose_m   | rf      |       16 | kpts          | oneeuro  | person  |     0.8898 |     0.8863 |           0.063 |        4629 |
| A3_features | rtmpose_m   | rf      |       16 | both          | oneeuro  | person  |     0.8931 |     0.8897 |           0.076 |        4629 |

### A4_filter

| group     | pose_kpts   | model   |   window | feature_set   | filter   | split   |   accuracy |   macro_f1 |   ms_per_window |   n_windows |
|:----------|:------------|:--------|---------:|:--------------|:---------|:--------|-----------:|-----------:|----------------:|------------:|
| A4_filter | rtmpose_m   | rf      |       16 | both          | none     | person  |     0.8952 |     0.8921 |           0.08  |        4629 |
| A4_filter | rtmpose_m   | rf      |       16 | both          | ema      | person  |     0.8935 |     0.8901 |           0.071 |        4629 |
| A4_filter | rtmpose_m   | rf      |       16 | both          | oneeuro  | person  |     0.8931 |     0.8897 |           0.071 |        4629 |

### A4_filter_rules

| group           | pose_kpts   | model   |   window | feature_set   | filter   | split   |   accuracy |   macro_f1 |   ms_per_window |   n_windows |
|:----------------|:------------|:--------|---------:|:--------------|:---------|:--------|-----------:|-----------:|----------------:|------------:|
| A4_filter_rules | rtmpose_m   | rules   |       16 | both          | none     | person  |     0.6544 |     0.6318 |           0.173 |        4629 |
| A4_filter_rules | rtmpose_m   | rules   |       16 | both          | ema      | person  |     0.655  |     0.632  |           0.171 |        4629 |
| A4_filter_rules | rtmpose_m   | rules   |       16 | both          | oneeuro  | person  |     0.6572 |     0.6369 |           0.173 |        4629 |

### A5_pose_model

| group         | pose_kpts   | model   |   window | feature_set   | filter   | split   |   accuracy |   macro_f1 |   ms_per_window |   n_windows |
|:--------------|:------------|:--------|---------:|:--------------|:---------|:--------|-----------:|-----------:|----------------:|------------:|
| A5_pose_model | rtmpose_m   | rf      |       16 | both          | oneeuro  | person  |     0.8931 |     0.8897 |           0.066 |        4629 |
| A5_pose_model | rtmpose_t   | rf      |       16 | both          | oneeuro  | person  |     0.9026 |     0.9013 |           0.079 |        4629 |

### Filter jitter vs lag

| filter   | params                   |   jitter_static |   lag_dynamic |   jitter_reduction_% |
|:---------|:-------------------------|----------------:|--------------:|---------------------:|
| none     | nan                      |         0.00744 |       0       |                  0   |
| ema      | alpha=0.7                |         0.00445 |       0.00392 |                 40.2 |
| ema      | alpha=0.5                |         0.00289 |       0.00761 |                 61.2 |
| ema      | alpha=0.3                |         0.00159 |       0.01417 |                 78.6 |
| oneeuro  | min_cutoff=1.0 beta=0.05 |         0.00186 |       0.00731 |                 75   |
| oneeuro  | min_cutoff=0.5 beta=0.05 |         0.00165 |       0.00793 |                 77.8 |
| oneeuro  | min_cutoff=1.0 beta=0.3  |         0.00321 |       0.00411 |                 56.9 |
