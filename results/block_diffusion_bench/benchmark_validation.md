# Measured benchmark vs RAPID-LLM estimate

Benchmark rows: `validation_scripts/block_diffusion_data/benchmark.csv` (39 rows).
Error is `(estimate - measured) / measured`. Positive means the estimate is high.

| metric | rows | mean abs error | worst error | worst row |
| --- | ---: | ---: | ---: | --- |
| tok_per_s | 37 | 16.2% | +51.7% | llamacpp_llama3_8b_f16_b1_o1024 |
| ttft_s | 10 | 24.5% | -47.0% | lmdeploy_llama2_13b_b1_p128_o128 |

## tok_per_s (tok/s)

| row | mode | b | R | calls per block | batch | prompt | decode | tp | pp | estimate | measured | error |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lmdeploy_llama2_7b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 86.72 | 102.2 | -15.2% |
| lmdeploy_llama2_7b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 85.66 | 98.92 | -13.4% |
| lmdeploy_llama2_7b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 77.9 | 86.1 | -9.5% |
| lmdeploy_llama2_7b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 81.92 | 93.78 | -12.6% |
| lmdeploy_llama2_7b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 992.6 | 1272 | -22.0% |
| lmdeploy_llama2_7b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 833.9 | 1011 | -17.5% |
| lmdeploy_llama2_7b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 433 | 348.9 | +24.1% |
| lmdeploy_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 577.4 | 601.6 | -4.0% |
| lmdeploy_llama2_7b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 1524 | 2125 | -28.3% |
| lmdeploy_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 1176 | 1462 | -19.5% |
| lmdeploy_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 510.4 | 450.4 | +13.3% |
| lmdeploy_llama2_7b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 723.2 | 733.3 | -1.4% |
| lmdeploy_llama2_7b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 2080 | 3024 | -31.2% |
| lmdeploy_llama2_7b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 1480 | 1852 | -20.1% |
| lmdeploy_llama2_7b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 560.5 | 493.5 | +13.6% |
| lmdeploy_llama2_7b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 827.7 | 755.6 | +9.5% |
| lmdeploy_llama2_13b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 53.12 | 56.58 | -6.1% |
| lmdeploy_llama2_13b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 52.5 | 55.29 | -5.0% |
| lmdeploy_llama2_13b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 47.42 | 48.99 | -3.2% |
| lmdeploy_llama2_13b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 50.27 | 52.12 | -3.6% |
| lmdeploy_llama2_13b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 610.4 | 757.3 | -19.4% |
| lmdeploy_llama2_13b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 519.5 | 605.9 | -14.3% |
| lmdeploy_llama2_13b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 255.2 | 257.9 | -1.0% |
| lmdeploy_llama2_13b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 360.7 | 366.7 | -1.6% |
| lmdeploy_llama2_13b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 937.9 | 1301 | -27.9% |
| lmdeploy_llama2_13b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 738.4 | 860.1 | -14.2% |
| lmdeploy_llama2_13b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 299 | 291.5 | +2.6% |
| lmdeploy_llama2_13b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 454.2 | 389.6 | +16.6% |
| lmdeploy_llama2_13b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 1282 | 2033 | -37.0% |
| lmdeploy_llama2_13b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 935.5 | 998.9 | -6.3% |
| lmdeploy_llama2_13b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 327.1 | 286.3 | +14.2% |
| lmdeploy_llama2_13b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 521.8 | 387.9 | +34.5% |
| trtllm_llama2_7b_b256_p128_o128 | autoregressive | 1 | 1 | 1 | 256 | 128 | 128 | 1 | 1 | 2641 | 5353 | -50.7% |
| trtllm_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 1176 | 1518 | -22.5% |
| trtllm_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 510.4 | 547 | -6.7% |
| trtllm_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 577.4 | 613 | -5.8% |
| llamacpp_llama3_8b_f16_b1_o1024 | autoregressive | 1 | 1 | 1 | 1 | 1 | 1024 | 1 | 1 | 82.78 | 54.56 | +51.7% |
| trtllm_llama2_7b_ttft_p128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 86.72 |  |  |
| trtllm_llama2_7b_ttft_p2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 77.9 |  |  |

## ttft_s (s)

| row | mode | b | R | calls per block | batch | prompt | decode | tp | pp | estimate | measured | error |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lmdeploy_llama2_7b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 0.01326 | 0.022 | -39.7% |
| lmdeploy_llama2_7b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 0.01326 | 0.022 | -39.7% |
| lmdeploy_llama2_7b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 0.119 | 0.139 | -14.4% |
| lmdeploy_llama2_7b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 0.119 | 0.14 | -15.0% |
| lmdeploy_llama2_7b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 0.1066 |  |  |
| lmdeploy_llama2_7b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 0.1066 |  |  |
| lmdeploy_llama2_7b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 1.788 |  |  |
| lmdeploy_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 1.788 |  |  |
| lmdeploy_llama2_7b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 0.2043 |  |  |
| lmdeploy_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 0.2043 |  |  |
| lmdeploy_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 3.571 |  |  |
| lmdeploy_llama2_7b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 3.571 |  |  |
| lmdeploy_llama2_7b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 0.4019 |  |  |
| lmdeploy_llama2_7b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 0.4019 |  |  |
| lmdeploy_llama2_7b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 7.136 |  |  |
| lmdeploy_llama2_7b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 7.136 |  |  |
| lmdeploy_llama2_13b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 0.02121 | 0.04 | -47.0% |
| lmdeploy_llama2_13b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 0.02121 | 0.04 | -47.0% |
| lmdeploy_llama2_13b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 0.2144 | 0.242 | -11.4% |
| lmdeploy_llama2_13b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 0.2144 | 0.243 | -11.8% |
| lmdeploy_llama2_13b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 0.1951 |  |  |
| lmdeploy_llama2_13b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 0.1951 |  |  |
| lmdeploy_llama2_13b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 3.324 |  |  |
| lmdeploy_llama2_13b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 3.324 |  |  |
| lmdeploy_llama2_13b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 0.384 |  |  |
| lmdeploy_llama2_13b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 0.384 |  |  |
| lmdeploy_llama2_13b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 6.635 |  |  |
| lmdeploy_llama2_13b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 6.635 |  |  |
| lmdeploy_llama2_13b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 0.7616 |  |  |
| lmdeploy_llama2_13b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 0.7616 |  |  |
| lmdeploy_llama2_13b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 13.26 |  |  |
| lmdeploy_llama2_13b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 13.26 |  |  |
| trtllm_llama2_7b_b256_p128_o128 | autoregressive | 1 | 1 | 1 | 256 | 128 | 128 | 1 | 1 | 1.59 |  |  |
| trtllm_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 0.2043 |  |  |
| trtllm_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 3.571 |  |  |
| trtllm_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 1.788 |  |  |
| llamacpp_llama3_8b_f16_b1_o1024 | autoregressive | 1 | 1 | 1 | 1 | 1 | 1024 | 1 | 1 | 0.01245 |  |  |
| trtllm_llama2_7b_ttft_p128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 0.01326 | 0.0161 | -17.7% |
| trtllm_llama2_7b_ttft_p2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 0.119 | 0.1205 | -1.3% |

## decode_s (s)

| row | mode | b | R | calls per block | batch | prompt | decode | tp | pp | estimate | measured | error |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lmdeploy_llama2_7b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 1.463 |  |  |
| lmdeploy_llama2_7b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 23.9 |  |  |
| lmdeploy_llama2_7b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 1.524 |  |  |
| lmdeploy_llama2_7b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 24.88 |  |  |
| lmdeploy_llama2_7b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 1.957 |  |  |
| lmdeploy_llama2_7b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 39.19 |  |  |
| lmdeploy_llama2_7b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 2.942 |  |  |
| lmdeploy_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 54.96 |  |  |
| lmdeploy_llama2_7b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 2.483 |  |  |
| lmdeploy_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 55.51 |  |  |
| lmdeploy_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 4.455 |  |  |
| lmdeploy_llama2_7b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 87.05 |  |  |
| lmdeploy_llama2_7b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 3.537 |  |  |
| lmdeploy_llama2_7b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 88.13 |  |  |
| lmdeploy_llama2_7b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 7.48 |  |  |
| lmdeploy_llama2_7b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 151.2 |  |  |
| lmdeploy_llama2_13b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 2.389 |  |  |
| lmdeploy_llama2_13b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 38.99 |  |  |
| lmdeploy_llama2_13b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 2.485 |  |  |
| lmdeploy_llama2_13b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 40.53 |  |  |
| lmdeploy_llama2_13b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 3.16 |  |  |
| lmdeploy_llama2_13b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 62.88 |  |  |
| lmdeploy_llama2_13b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 4.7 |  |  |
| lmdeploy_llama2_13b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 87.52 |  |  |
| lmdeploy_llama2_13b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 3.983 |  |  |
| lmdeploy_llama2_13b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 88.37 |  |  |
| lmdeploy_llama2_13b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 7.063 |  |  |
| lmdeploy_llama2_13b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 137.7 |  |  |
| lmdeploy_llama2_13b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 5.629 |  |  |
| lmdeploy_llama2_13b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 139.4 |  |  |
| lmdeploy_llama2_13b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 11.79 |  |  |
| lmdeploy_llama2_13b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 237.9 |  |  |
| trtllm_llama2_7b_b256_p128_o128 | autoregressive | 1 | 1 | 1 | 256 | 128 | 128 | 1 | 1 | 10.82 |  |  |
| trtllm_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 55.51 |  |  |
| trtllm_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 4.455 |  |  |
| trtllm_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 54.96 |  |  |
| llamacpp_llama3_8b_f16_b1_o1024 | autoregressive | 1 | 1 | 1 | 1 | 1 | 1024 | 1 | 1 | 12.37 |  |  |
| trtllm_llama2_7b_ttft_p128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 1.463 |  |  |
| trtllm_llama2_7b_ttft_p2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 1.524 |  |  |

## total_s (s)

| row | mode | b | R | calls per block | batch | prompt | decode | tp | pp | estimate | measured | error |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lmdeploy_llama2_7b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 1.476 |  |  |
| lmdeploy_llama2_7b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 23.91 |  |  |
| lmdeploy_llama2_7b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 1.643 |  |  |
| lmdeploy_llama2_7b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 25 |  |  |
| lmdeploy_llama2_7b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 2.063 |  |  |
| lmdeploy_llama2_7b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 39.3 |  |  |
| lmdeploy_llama2_7b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 4.73 |  |  |
| lmdeploy_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 56.75 |  |  |
| lmdeploy_llama2_7b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 2.688 |  |  |
| lmdeploy_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 55.71 |  |  |
| lmdeploy_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 8.025 |  |  |
| lmdeploy_llama2_7b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 90.62 |  |  |
| lmdeploy_llama2_7b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 3.939 |  |  |
| lmdeploy_llama2_7b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 88.54 |  |  |
| lmdeploy_llama2_7b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 14.62 |  |  |
| lmdeploy_llama2_7b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 158.4 |  |  |
| lmdeploy_llama2_13b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 2.41 |  |  |
| lmdeploy_llama2_13b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 39.01 |  |  |
| lmdeploy_llama2_13b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 2.699 |  |  |
| lmdeploy_llama2_13b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 40.74 |  |  |
| lmdeploy_llama2_13b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 3.355 |  |  |
| lmdeploy_llama2_13b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 63.08 |  |  |
| lmdeploy_llama2_13b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 8.024 |  |  |
| lmdeploy_llama2_13b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 90.85 |  |  |
| lmdeploy_llama2_13b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 4.367 |  |  |
| lmdeploy_llama2_13b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 88.76 |  |  |
| lmdeploy_llama2_13b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 13.7 |  |  |
| lmdeploy_llama2_13b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 144.3 |  |  |
| lmdeploy_llama2_13b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 6.391 |  |  |
| lmdeploy_llama2_13b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 140.1 |  |  |
| lmdeploy_llama2_13b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 25.05 |  |  |
| lmdeploy_llama2_13b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 251.2 |  |  |
| trtllm_llama2_7b_b256_p128_o128 | autoregressive | 1 | 1 | 1 | 256 | 128 | 128 | 1 | 1 | 12.41 |  |  |
| trtllm_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 55.71 |  |  |
| trtllm_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 8.025 |  |  |
| trtllm_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 56.75 |  |  |
| llamacpp_llama3_8b_f16_b1_o1024 | autoregressive | 1 | 1 | 1 | 1 | 1 | 1024 | 1 | 1 | 12.38 |  |  |
| trtllm_llama2_7b_ttft_p128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 1.476 |  |  |
| trtllm_llama2_7b_ttft_p2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 1.643 |  |  |

## peak_mem_gib (GiB)

| row | mode | b | R | calls per block | batch | prompt | decode | tp | pp | estimate | measured | error |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lmdeploy_llama2_7b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 12.43 |  |  |
| lmdeploy_llama2_7b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 13.37 |  |  |
| lmdeploy_llama2_7b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 13.43 |  |  |
| lmdeploy_llama2_7b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 14.31 |  |  |
| lmdeploy_llama2_7b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 14.31 |  |  |
| lmdeploy_llama2_7b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 29.31 |  |  |
| lmdeploy_llama2_7b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 30.26 |  |  |
| lmdeploy_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 44.31 |  |  |
| lmdeploy_llama2_7b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 16.31 |  |  |
| lmdeploy_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 46.31 |  |  |
| lmdeploy_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 48.21 |  |  |
| lmdeploy_llama2_7b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 76.31 |  |  |
| lmdeploy_llama2_7b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 20.31 |  |  |
| lmdeploy_llama2_7b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 80.31 |  |  |
| lmdeploy_llama2_7b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 84.12 |  |  |
| lmdeploy_llama2_7b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 140.3 |  |  |
| lmdeploy_llama2_13b_b1_p128_o128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 24.13 |  |  |
| lmdeploy_llama2_13b_b1_p128_o2048 | autoregressive | 1 | 1 | 1 | 1 | 128 | 2048 | 1 | 1 | 25.6 |  |  |
| lmdeploy_llama2_13b_b1_p2048_o128 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 25.63 |  |  |
| lmdeploy_llama2_13b_b1_p2048_o2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 2048 | 1 | 1 | 27.06 |  |  |
| lmdeploy_llama2_13b_b16_p128_o128 | autoregressive | 1 | 1 | 1 | 16 | 128 | 128 | 1 | 1 | 27.06 |  |  |
| lmdeploy_llama2_13b_b16_p128_o2048 | autoregressive | 1 | 1 | 1 | 16 | 128 | 2048 | 1 | 1 | 50.5 |  |  |
| lmdeploy_llama2_13b_b16_p2048_o128 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 128 | 1 | 1 | 50.94 |  |  |
| lmdeploy_llama2_13b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 73.94 |  |  |
| lmdeploy_llama2_13b_b32_p128_o128 | autoregressive | 1 | 1 | 1 | 32 | 128 | 128 | 1 | 1 | 30.19 |  |  |
| lmdeploy_llama2_13b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 77.06 |  |  |
| lmdeploy_llama2_13b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 77.94 |  |  |
| lmdeploy_llama2_13b_b32_p2048_o2048 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 2048 | 1 | 1 | 123.9 |  |  |
| lmdeploy_llama2_13b_b64_p128_o128 | autoregressive | 1 | 1 | 1 | 64 | 128 | 128 | 1 | 1 | 36.44 |  |  |
| lmdeploy_llama2_13b_b64_p128_o2048 | autoregressive | 1 | 1 | 1 | 64 | 128 | 2048 | 1 | 1 | 130.2 |  |  |
| lmdeploy_llama2_13b_b64_p2048_o128 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 128 | 1 | 1 | 131.9 |  |  |
| lmdeploy_llama2_13b_b64_p2048_o2048 | autoregressive | 1 | 1 | 1 | 64 | 2048 | 2048 | 1 | 1 | 223.9 |  |  |
| trtllm_llama2_7b_b256_p128_o128 | autoregressive | 1 | 1 | 1 | 256 | 128 | 128 | 1 | 1 | 44.32 |  |  |
| trtllm_llama2_7b_b32_p128_o2048 | autoregressive | 1 | 1 | 1 | 32 | 128 | 2048 | 1 | 1 | 46.31 |  |  |
| trtllm_llama2_7b_b32_p2048_o128 | autoregressive | 1 | 1 | 1 | 32 | 2048 | 128 | 1 | 1 | 48.21 |  |  |
| trtllm_llama2_7b_b16_p2048_o2048 | autoregressive | 1 | 1 | 1 | 16 | 2048 | 2048 | 1 | 1 | 44.31 |  |  |
| llamacpp_llama3_8b_f16_b1_o1024 | autoregressive | 1 | 1 | 1 | 1 | 1 | 1024 | 1 | 1 | 15.08 |  |  |
| trtllm_llama2_7b_ttft_p128 | autoregressive | 1 | 1 | 1 | 1 | 128 | 128 | 1 | 1 | 12.43 |  |  |
| trtllm_llama2_7b_ttft_p2048 | autoregressive | 1 | 1 | 1 | 1 | 2048 | 128 | 1 | 1 | 13.43 |  |  |

Estimated peak memory exceeds the device on: lmdeploy_llama2_7b_b64_p128_o2048, lmdeploy_llama2_7b_b64_p2048_o128, lmdeploy_llama2_7b_b64_p2048_o2048, lmdeploy_llama2_13b_b32_p2048_o2048, lmdeploy_llama2_13b_b64_p128_o2048, lmdeploy_llama2_13b_b64_p2048_o128, lmdeploy_llama2_13b_b64_p2048_o2048.

Plot: `benchmark_validation.png` (estimate against measured, one panel per metric).
