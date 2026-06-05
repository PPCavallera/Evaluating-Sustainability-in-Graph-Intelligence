#!/bin/bash

# Loop from 1 to 16
for i in {1..10}; do
    sudo-g5k;
    sudo -s
    export OMP_NUM_THREADS=$i
    export MKL_NUM_THREADS=$i
    export OPENBLAS_NUM_THREADS=$i
    export VECLIB_MAXIMUM_THREADS=$i
    export NUMEXPR_NUM_THREADS=$i

    source /home/pcavalle/envs/clean_pytorch/bin/activate
    sudo /home/pcavalle/envs/clean_pytorch/bin/python3 main_cluster10.py
done