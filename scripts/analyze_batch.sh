#!/bin/bash

# The folder that contains all of the data folders/files
dataFolder="/bucket/BandiU/Jack/data/scans"

python3 analyze_cli.py -p 6 "${dataFolder}/2024-11-15_LG_A_PNG/" -t 4.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-11-15_LG_B_PNG/" -t 4.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-11-15_LG_G_PNG/" -t 4.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-11-15_LG_P_PNG/" -t 4.0 --clean

python3 analyze_cli.py -p 6 "${dataFolder}/2024-11-26_LG_C_PNG/" -t 4.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-11-27_ST_D_PNG/" -t 4.0 --clean
