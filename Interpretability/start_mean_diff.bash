#!/bin/bash

python Interpretability/take_mean_diff.py \
    --step0 Interpretability/test_step_0.pt \
    --step1 Interpretability/test_step_180.pt \
    --out Interpretability/mean_diff.pt
