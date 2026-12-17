# Measured results - real M5 data

Generated from `results/m5/` (run 2026-11-20T00:28:07.187012+00:00, seed 42, 300 series x 1913 days).

## Overall metrics - validation
```
         model             backend  n_series  wmape   mase   rmse    mae    bias  wrmsse_bottom_up  train_seconds  inference_seconds
         naive                 NaN       300 1.1586 2.7845 2.5794 1.2265  0.3646            1.6989         0.0004             0.0087
seasonal_naive                 NaN       300 1.0139 2.2440 2.1753 1.0735  0.0542            1.2292         0.0000             0.0057
moving_average                 NaN       300 0.8261 1.8566 1.7440 0.8745  0.0079            1.0196         0.0000             0.0062
       sarimax statsmodels_sarimax        20 0.7875    NaN 2.3544 1.3049  0.2319               NaN         0.0072            22.4415
           gbm            lightgbm       300 0.8176 1.8775 1.6962 0.8655 -0.0335            0.7995        51.1223             0.2390
          lstm             pytorch       300 0.7680 1.5718 1.9263 0.8131 -0.4529            1.4992       116.4865             0.0868
           tft             pytorch       300 0.7680 1.5076 2.0694 0.8131 -0.4487            1.5134      2216.8727             0.4724
```

## Overall metrics - test
```
         model             backend  n_series  wmape   mase   rmse    mae    bias  wrmsse_bottom_up  train_seconds  inference_seconds
         naive                 NaN       300 1.0782 2.0290 2.8913 1.2440  0.3579            1.5052         0.0000             0.0281
seasonal_naive                 NaN       300 0.9036 1.7659 2.1724 1.0426 -0.0371            1.0222         0.0000             0.0216
moving_average                 NaN       300 0.7660 1.5965 1.7123 0.8838 -0.0298            0.9308         0.0000             0.0227
       sarimax statsmodels_sarimax        20 0.6985    NaN 2.2634 1.1083  0.0656               NaN         0.0005            80.9459
           gbm            lightgbm       300 0.7718 1.7021 1.6550 0.8905 -0.0134            0.7440        62.0891             0.8867
          lstm             pytorch       300 0.7361 1.3734 1.9925 0.8494 -0.5112            1.5712        63.7818             0.2553
           tft             pytorch       300 0.7071 1.2886 2.0248 0.8159 -0.4686            1.4491      2448.7181             1.3627
```

## Overall metrics - validation_common_subset
```
         model backend  n_series  wmape  mase   rmse    mae    bias  wrmsse_bottom_up  train_seconds  inference_seconds
         naive     NaN        20 0.9871   NaN 2.8479 1.6357  0.5429               NaN            NaN                NaN
seasonal_naive     NaN        20 0.8858   NaN 2.6639 1.4679  0.2143               NaN            NaN                NaN
moving_average     NaN        20 0.7693   NaN 2.1970 1.2749  0.0482               NaN            NaN                NaN
       sarimax     NaN        20 0.7875   NaN 2.3544 1.3049  0.2319               NaN            NaN                NaN
           gbm     NaN        20 0.7560   NaN 2.2599 1.2529  0.0116               NaN            NaN                NaN
          lstm     NaN        20 0.7279   NaN 2.2324 1.2063 -0.4405               NaN            NaN                NaN
           tft     NaN        20 0.7313   NaN 2.2366 1.2118 -0.4148               NaN            NaN                NaN
```

## Overall metrics - test_common_subset
```
         model backend  n_series  wmape  mase   rmse    mae    bias  wrmsse_bottom_up  train_seconds  inference_seconds
         naive     NaN        20 1.0591   NaN 4.4276 1.6804  0.6634               NaN            NaN                NaN
seasonal_naive     NaN        20 0.8711   NaN 3.3657 1.3821  0.1134               NaN            NaN                NaN
moving_average     NaN        20 0.6967   NaN 2.3683 1.1055 -0.0777               NaN            NaN                NaN
       sarimax     NaN        20 0.6985   NaN 2.2634 1.1083  0.0656               NaN            NaN                NaN
           gbm     NaN        20 0.7208   NaN 2.3658 1.1436  0.1119               NaN            NaN                NaN
          lstm     NaN        20 0.6400   NaN 2.4704 1.0154 -0.5473               NaN            NaN                NaN
           tft     NaN        20 0.6107   NaN 2.2758 0.9690 -0.4238               NaN            NaN                NaN
```

> wrmsse_bottom_up = M5 WRMSSE formula on this subset/window from bottom-level forecasts aggregated up the hierarchy; NOT comparable with the official leaderboard. NaN = model does not cover all series.

## WMAPE by demand class (test; classes from history before the first evaluated origin)
```
demand_class  n_rows    mae   rmse  wmape    bias          model
     erratic   336.0 2.3869 3.1670 1.0470  1.7202          naive
intermittent 26096.0 0.9861 2.4127 1.0327  0.2296          naive
       lumpy  6496.0 1.8401 3.4864 1.2890  0.5682          naive
      smooth   672.0 4.9241 8.3321 0.8687  2.6235          naive
     erratic   336.0 1.9167 2.6480 0.8407  0.1250 seasonal_naive
intermittent 26096.0 0.8523 1.7738 0.8925 -0.0541 seasonal_naive
       lumpy  6496.0 1.4712 2.7075 1.0306 -0.0057 seasonal_naive
      smooth   672.0 3.8497 6.2770 0.6792  0.2366 seasonal_naive
     erratic   336.0 1.5980 2.2198 0.7010 -0.0417 moving_average
intermittent 26096.0 0.7509 1.4969 0.7864 -0.0412 moving_average
       lumpy  6496.0 1.1996 2.0095 0.8404  0.0208 moving_average
      smooth   672.0 2.6330 4.2532 0.4645 -0.0729 moving_average
     erratic   336.0 1.5859 2.1757 0.6956  0.0465            gbm
intermittent 26096.0 0.7540 1.4191 0.7895 -0.0479            gbm
       lumpy  6496.0 1.2092 1.9776 0.8471  0.0715            gbm
      smooth   672.0 2.7638 4.3099 0.4876  0.4766            gbm
     erratic   336.0 1.5676 2.3344 0.6876 -0.8094           lstm
intermittent 26096.0 0.7219 1.8404 0.7560 -0.4609           lstm
       lumpy  6496.0 1.1280 2.1238 0.7902 -0.6048           lstm
      smooth   672.0 2.7459 4.5442 0.4844 -1.4112           lstm
     erratic   336.0 1.5414 2.2060 0.6761 -0.3430            tft
intermittent 26096.0 0.6956 1.9334 0.7284 -0.4503            tft
       lumpy  6496.0 1.0815 2.0463 0.7576 -0.5250            tft
      smooth   672.0 2.5567 4.1134 0.4511 -0.6983            tft
```

## Prediction-interval calibration (q10-q90, nominal 80%)
```
model      phase  nominal_coverage  empirical_coverage_q10_q90  mean_interval_width  n_rows
  tft validation               0.8                      0.8917               2.3714    8400
  tft       test               0.8                      0.8868               2.4852   33600
```

## Hierarchy WRMSSE (mean over origins)
```
                    method  wrmsse
 bottom_up_gbm_bottom_only  0.7440
       bottom_up_gbm_nodes  0.7531
bottom_up_lstm_bottom_only  1.5712
  bottom_up_seasonal_naive  1.0222
 bottom_up_tft_bottom_only  1.4491
            flat_gbm_nodes  0.7991
       flat_seasonal_naive  1.0222
     mint_shrink_gbm_nodes  0.7524
             ols_gbm_nodes  0.7770
      wls_struct_gbm_nodes  0.7538
         wls_var_gbm_nodes  0.7524
```

## Group-level importance shares (different quantities; not equivalent)
```
         source         group  share
gbm_permutation sales_history 0.7366
gbm_permutation         price 0.0711
gbm_permutation      calendar 0.1001
gbm_permutation    static_ids 0.0922
gbm_permutation horizon_index 0.0000
gbm_permutation         other 0.0000
       gbm_shap sales_history 0.4446
       gbm_shap         price 0.3325
       gbm_shap      calendar 0.1039
       gbm_shap    static_ids 0.0682
       gbm_shap horizon_index 0.0508
       gbm_shap         other 0.0000
tft_encoder_vsn sales_history 0.6031
tft_encoder_vsn         price 0.0668
tft_encoder_vsn      calendar 0.3300
tft_encoder_vsn    static_ids 0.0000
tft_encoder_vsn horizon_index 0.0000
tft_encoder_vsn         other 0.0000
tft_decoder_vsn sales_history 0.0000
tft_decoder_vsn         price 0.0000
tft_decoder_vsn      calendar 1.0000
tft_decoder_vsn    static_ids 0.0000
tft_decoder_vsn horizon_index 0.0000
tft_decoder_vsn         other 0.0000
 tft_static_vsn sales_history 0.0000
 tft_static_vsn         price 0.0000
 tft_static_vsn      calendar 0.0000
 tft_static_vsn    static_ids 1.0000
 tft_static_vsn horizon_index 0.0000
 tft_static_vsn         other 0.0000
```

## Hierarchy coherence (max |node - sum of bottom|)
```
 origin                     method  max_abs_gap  coherent
   1800        flat_seasonal_naive       0.0000      True
   1800   bottom_up_seasonal_naive       0.0000      True
   1800             flat_gbm_nodes      73.3277     False
   1800        bottom_up_gbm_nodes       0.0000      True
   1800              ols_gbm_nodes       0.0000      True
   1800       wls_struct_gbm_nodes       0.0000      True
   1800          wls_var_gbm_nodes       0.0000      True
   1800      mint_shrink_gbm_nodes       0.0000      True
   1800  bottom_up_gbm_bottom_only       0.0000      True
   1800 bottom_up_lstm_bottom_only       0.0000      True
   1800  bottom_up_tft_bottom_only       0.0000      True
   1828        flat_seasonal_naive       0.0000      True
   1828   bottom_up_seasonal_naive       0.0000      True
   1828             flat_gbm_nodes      71.3300     False
   1828        bottom_up_gbm_nodes       0.0000      True
   1828              ols_gbm_nodes       0.0000      True
   1828       wls_struct_gbm_nodes       0.0000      True
   1828          wls_var_gbm_nodes       0.0000      True
   1828      mint_shrink_gbm_nodes       0.0000      True
   1828  bottom_up_gbm_bottom_only       0.0000      True
   1828 bottom_up_lstm_bottom_only       0.0000      True
   1828  bottom_up_tft_bottom_only       0.0000      True
   1856        flat_seasonal_naive       0.0000      True
   1856   bottom_up_seasonal_naive       0.0000      True
   1856             flat_gbm_nodes      59.6567     False
   1856        bottom_up_gbm_nodes       0.0000      True
   1856              ols_gbm_nodes       0.0000      True
   1856       wls_struct_gbm_nodes       0.0000      True
   1856          wls_var_gbm_nodes       0.0000      True
   1856      mint_shrink_gbm_nodes       0.0000      True
   1856  bottom_up_gbm_bottom_only       0.0000      True
   1856 bottom_up_lstm_bottom_only       0.0000      True
   1856  bottom_up_tft_bottom_only       0.0000      True
   1884        flat_seasonal_naive       0.0000      True
   1884   bottom_up_seasonal_naive       0.0000      True
   1884             flat_gbm_nodes      74.3359     False
   1884        bottom_up_gbm_nodes       0.0000      True
   1884              ols_gbm_nodes       0.0000      True
   1884       wls_struct_gbm_nodes       0.0000      True
   1884          wls_var_gbm_nodes       0.0000      True
   1884      mint_shrink_gbm_nodes       0.0000      True
   1884  bottom_up_gbm_bottom_only       0.0000      True
   1884 bottom_up_lstm_bottom_only       0.0000      True
   1884  bottom_up_tft_bottom_only       0.0000      True
```

## Hierarchy WMAPE by level (test origin)
```
           level  bottom_up_gbm_bottom_only  bottom_up_gbm_nodes  bottom_up_lstm_bottom_only  bottom_up_seasonal_naive  bottom_up_tft_bottom_only  flat_gbm_nodes  flat_seasonal_naive  mint_shrink_gbm_nodes  ols_gbm_nodes  wls_struct_gbm_nodes  wls_var_gbm_nodes
        category                     0.1134               0.1127                      0.4449                    0.1702                     0.4069          0.1380               0.1702                 0.1154         0.1242                0.1157             0.1154
      department                     0.1594               0.1603                      0.4483                    0.2186                     0.4105          0.1654               0.2186                 0.1606         0.1657                0.1607             0.1606
            item                     0.7593               0.7496                      0.7299                    0.8926                     0.7022          0.7509               0.8926                 0.7494         0.7398                0.7487             0.7494
      item_state                     0.7677               0.7575                      0.7345                    0.9008                     0.7055          0.7582               0.9008                 0.7572         0.7473                0.7564             0.7572
      item_store                     0.7717               0.7615                      0.7362                    0.9034                     0.7070          0.7615               0.9034                 0.7611         0.7510                0.7601             0.7611
           state                     0.1214               0.1260                      0.4460                    0.1631                     0.4065          0.1357               0.1631                 0.1257         0.1317                0.1261             0.1257
  state_category                     0.1851               0.1870                      0.4534                    0.2558                     0.4150          0.1924               0.2558                 0.1875         0.1950                0.1876             0.1875
state_department                     0.2567               0.2589                      0.4731                    0.3455                     0.4369          0.2633               0.3455                 0.2587         0.2607                0.2581             0.2587
           store                     0.2052               0.2120                      0.4556                    0.2819                     0.4186          0.2154               0.2819                 0.2121         0.2154                0.2119             0.2121
  store_category                     0.3102               0.3162                      0.4916                    0.4193                     0.4591          0.3205               0.4193                 0.3163         0.3209                0.3164             0.3163
store_department                     0.4153               0.4195                      0.5399                    0.5433                     0.5107          0.4210               0.5433                 0.4191         0.4200                0.4187             0.4191
           total                     0.0798               0.0772                      0.4441                    0.1264                     0.4065          0.1147               0.1264                 0.0791         0.0894                0.0798             0.0791
```

## Inventory simulation (ASSUMPTION-DRIVEN, simulated)
```
                 policy  service_level  lead_time_days origin  stockout_rate  fill_rate  unmet_units  avg_inventory_units  avg_excess_units  n_orders  total_cost
 baseline_trailing_mean           0.90               3   1800         0.0814     0.8851    1058.5867               3.3437            1.3140      3300   8220.3200
forecast_seasonal_naive           0.90               3   1800         0.0414     0.9270     672.2716               4.9365            2.3706      2614   6729.6073
           forecast_gbm           0.90               3   1800         0.0689     0.9070     856.2765               3.4635            1.4598      5734  12906.1362
          forecast_lstm           0.90               3   1800         0.1386     0.7898    1935.9809               1.9942            0.6553      4390  11051.0029
           forecast_tft           0.90               3   1800         0.1313     0.8190    1666.9210               2.2453            0.7235      3836   9716.1362
 baseline_trailing_mean           0.95               3   1800         0.0575     0.9114     816.4167               4.0089            1.7002      3291   8071.9195
forecast_seasonal_naive           0.95               3   1800         0.0283     0.9457     499.8161               5.9604            3.0992      2623   6747.1656
           forecast_gbm           0.95               3   1800         0.0479     0.9337     610.7983               4.1672            1.8812      5748  12806.8840
          forecast_lstm           0.95               3   1800         0.1060     0.8424    1451.4416               2.6425            0.9595      4430  10755.3766
           forecast_tft           0.95               3   1800         0.0956     0.8681    1214.7326               2.9270            1.0517      3888   9482.4742
 baseline_trailing_mean           0.99               3   1800         0.0363     0.9404     548.9795               5.3376            2.5661      3274   7993.6904
forecast_seasonal_naive           0.99               3   1800         0.0198     0.9631     339.5859               7.9496            4.6743      2667   7009.1229
           forecast_gbm           0.99               3   1800         0.0245     0.9638     333.2731               5.5674            2.8131      5766  12800.5879
          forecast_lstm           0.99               3   1800         0.0632     0.9092     836.7679               3.9899            1.7164      4462  10431.0748
           forecast_tft           0.99               3   1800         0.0548     0.9262     679.8422               4.3428            1.8632      3938   9285.4351
 baseline_trailing_mean           0.90               3   1828         0.0910     0.8537    1449.4983               3.2200            1.2182      3449   8888.4549
forecast_seasonal_naive           0.90               3   1828         0.0619     0.8947    1043.2920               5.0332            2.5391      2871   7630.8718
           forecast_gbm           0.90               3   1828         0.0804     0.8790    1198.6025               3.5705            1.5431      5636  13070.4382
          forecast_lstm           0.90               3   1828         0.1436     0.7868    2112.2051               2.4183            0.9081      4745  12008.4740
           forecast_tft           0.90               3   1828         0.1458     0.7914    2067.3440               2.3365            0.8466      4056  10571.8719
 baseline_trailing_mean           0.95               3   1828         0.0720     0.8784    1204.9213               3.8500            1.5693      3437   8725.7219
forecast_seasonal_naive           0.95               3   1828         0.0456     0.9152     840.6389               6.0348            3.2347      2895   7644.4778
           forecast_gbm           0.95               3   1828         0.0592     0.9043     948.0488               4.2691            1.9562      5652  12969.2574
          forecast_lstm           0.95               3   1828         0.1131     0.8320    1664.9741               3.0808            1.2478      4771  11724.5412
           forecast_tft           0.95               3   1828         0.1148     0.8380    1604.7771               3.0065            1.1762      4116  10341.8695
 baseline_trailing_mean           0.99               3   1828         0.0540     0.9103     888.7277               5.0963            2.3556      3424   8592.9019
forecast_seasonal_naive           0.99               3   1828         0.0317     0.9357     637.0016               7.9973            4.7494      2935   7850.5410
           forecast_gbm           0.99               3   1828         0.0380     0.9354     639.7182               5.6502            2.8614      5659  12906.9599
          forecast_lstm           0.99               3   1828         0.0737     0.8860    1129.8351               4.4570            2.0519      4793  11464.6152
           forecast_tft           0.99               3   1828         0.0750     0.8948    1042.7364               4.3984            1.9705      4156  10093.6693
 baseline_trailing_mean           0.90               3   1856         0.0743     0.8948    1025.6416               3.6039            1.3638      3526   8683.0888
forecast_seasonal_naive           0.90               3   1856         0.0592     0.9101     876.3213               4.7112            2.2204      2833   7333.7965
           forecast_gbm           0.90               3   1856         0.0735     0.8954    1019.9887               3.6537            1.5161      5619  12871.8044
          forecast_lstm           0.90               3   1856         0.1463     0.7812    2133.3536               2.3287            0.8714      4753  12030.5759
           forecast_tft           0.90               3   1856         0.1389     0.8038    1913.5224               2.4956            0.8822      4047  10426.7806
 baseline_trailing_mean           0.95               3   1856         0.0545     0.9196     784.4776               4.2914            1.7602      3529   8563.4284
forecast_seasonal_naive           0.95               3   1856         0.0424     0.9320     662.8025               5.7065            2.9192      2858   7337.4931
           forecast_gbm           0.95               3   1856         0.0537     0.9193     787.3000               4.3638            1.9442      5631  12782.4166
          forecast_lstm           0.95               3   1856         0.1179     0.8272    1684.8763               2.9904            1.2159      4783  11753.2691
           forecast_tft           0.95               3   1856         0.1110     0.8457    1504.3889               3.1919            1.2402      4091  10222.6283
 baseline_trailing_mean           0.99               3   1856         0.0365     0.9484     503.2530               5.6590            2.6418      3493   8439.9691
forecast_seasonal_naive           0.99               3   1856         0.0283     0.9536     452.6972               7.6661            4.4534      2879   7498.6094
           forecast_gbm           0.99               3   1856         0.0352     0.9464     522.8192               5.7730            2.8933      5638  12768.6900
          forecast_lstm           0.99               3   1856         0.0795     0.8835    1136.4486               4.3614            2.0434      4814  11497.1630
           forecast_tft           0.99               3   1856         0.0754     0.8966    1008.7572               4.6214            2.1071      4136  10057.1525
 baseline_trailing_mean           0.90               3   1884         0.0823     0.9041     949.3225               3.4703            1.2029      3669   8870.3273
forecast_seasonal_naive           0.90               3   1884         0.0592     0.9139     851.9358               4.9068            2.3109      2880   7436.2711
           forecast_gbm           0.90               3   1884         0.0737     0.9024     965.9805               3.6562            1.4411      5861  13302.2284
          forecast_lstm           0.90               3   1884         0.1581     0.7819    2158.5901               2.1915            0.7671      5071  12668.7597
           forecast_tft           0.90               3   1884         0.1461     0.8013    1966.4481               2.4239            0.7750      4343  11059.6678
 baseline_trailing_mean           0.95               3   1884         0.0588     0.9261     731.0149               4.1743            1.5966      3669   8770.3035
forecast_seasonal_naive           0.95               3   1884         0.0414     0.9362     631.0411               5.8988            3.0206      2912   7446.0408
           forecast_gbm           0.95               3   1884         0.0568     0.9254     738.3644               4.3641            1.8777      5871  13213.5301
          forecast_lstm           0.95               3   1884         0.1263     0.8306    1675.9954               2.8369            1.0895      5093  12338.5878
           forecast_tft           0.95               3   1884         0.1160     0.8443    1540.3214               3.1096            1.1212      4388  10838.7357
 baseline_trailing_mean           0.99               3   1884         0.0369     0.9515     479.6557               5.5648            2.4952      3639   8692.5443
forecast_seasonal_naive           0.99               3   1884         0.0254     0.9575     420.6930               7.8603            4.5597      2941   7623.2307
           forecast_gbm           0.99               3   1884         0.0374     0.9554     441.7892               5.7509            2.8435      5883  13173.9377
          forecast_lstm           0.99               3   1884         0.0846     0.8890    1098.2185               4.1964            1.8884      5123  12049.2145
           forecast_tft           0.99               3   1884         0.0827     0.8980    1009.3557               4.5218            1.9766      4427  10623.0199
 baseline_trailing_mean           0.90               3    all         0.0822     0.8844    4483.0490               3.4094            1.2747     13944  34662.1910
 baseline_trailing_mean           0.95               3    all         0.0607     0.9089    3536.8305               4.0812            1.6566     13926  34131.3733
 baseline_trailing_mean           0.99               3    all         0.0410     0.9377    2420.6159               5.4144            2.5147     13830  33719.1057
           forecast_gbm           0.90               3    all         0.0741     0.8960    4040.8483               3.5860            1.4900     22850  52150.6072
           forecast_gbm           0.95               3    all         0.0544     0.9207    3084.5114               4.2910            1.9148     22902  51772.0881
           forecast_gbm           0.99               3    all         0.0338     0.9503    1937.5997               5.6854            2.8528     22946  51650.1755
          forecast_lstm           0.90               3    all         0.1466     0.7849    8340.1296               2.2332            0.8005     18959  47758.8125
          forecast_lstm           0.95               3    all         0.1158     0.8331    6477.2874               2.8876            1.1282     19077  46571.7748
          forecast_lstm           0.99               3    all         0.0753     0.8919    4201.2701               4.2512            1.9250     19192  45442.0674
forecast_seasonal_naive           0.90               3    all         0.0554     0.9114    3443.8208               4.8969            2.3602     11198  29130.5467
forecast_seasonal_naive           0.95               3    all         0.0394     0.9323    2634.2986               5.9001            3.0684     11288  29175.1773
forecast_seasonal_naive           0.99               3    all         0.0263     0.9525    1849.9776               7.8683            4.6092     11422  29981.5040
           forecast_tft           0.90               3    all         0.1405     0.8039    7614.2355               2.3753            0.8068     16282  41774.4565
           forecast_tft           0.95               3    all         0.1093     0.8491    5864.2200               3.0588            1.1473     16483  40885.7077
           forecast_tft           0.99               3    all         0.0720     0.9039    3740.6915               4.4711            1.9793     16657  40059.2767
```

## Explanation reliability
- Attribution method: permutation importance (MAE increase) / occlusion; NOT SHAP
- Stability: {"n_vectors": 4, "n_features": 27, "n_pairs_used": 6, "n_pairs_skipped": 0, "mean_spearman": 0.8666056166056166, "min_spearman": 0.7985347985347986, "mean_topk_jaccard": 0.6825396825396824, "top_k": 5}
- Spearman(importance, prediction shift): 0.768
- SHAP: {"status": "computed"}

```
 k  shift_top_k  shift_random_mean  ratio_top_over_random  frac_random_beaten
 1       0.4816             0.0481                10.0083                 1.0
 3       0.6458             0.1738                 3.7147                 1.0
 5       0.6963             0.2289                 3.0423                 1.0
```
