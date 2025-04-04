#!/bin/bash

# The folder that contains all of the data folders/files
dataFolder="/bucket/BandiU/Jack/data/scans"

# This will run the analysis for all datasets that are processed
# (in jpg, png, or tif form) and have a mask.
for dataset in $(python3 dataset_status.py $dataFolder --list-good); do
    echo $dataset
    # Can change the temperature here
    python3 analyze_cli.py -p 6 $dataset -t 4.0 --clean
done

#python3 analyze_cli.py -p 6 "${dataFolder}/2024-11-11_LG_C_PNG/" -t 1.0 --clean
#python3 analyze_cli.py -p 6 "${dataFolder}/2024-11-11_LG_C_PNG/" -t 2.0 --clean
#python3 analyze_cli.py -p 6 "${dataFolder}/2024-11-11_LG_C_PNG/" -t 4.0 --clean
