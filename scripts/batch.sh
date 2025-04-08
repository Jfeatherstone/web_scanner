#!/bin/sh

#python3 preprocess_cli.py ~/Workspaces/data/scans/2024-10-08_LG_A -p 6
#python3 preprocess_cli.py ~/Workspaces/data/scans/2024-10-09_LG_A -p 6

dataFolder="/home/jack/Workspaces/data/scans"

python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-02_LG_A_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-02_LG_B_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-02_LG_C_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-08_LG_A_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-09_LG_A_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-10_LG_A_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-11_LG_A_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-21_LG_A_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-21_LG_B_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-21_LG_P_PNG/" -t 1.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-21_LG_G_PNG/" -t 1.0 --clean


python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-02_LG_A_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-02_LG_B_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-02_LG_C_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-08_LG_A_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-09_LG_A_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-10_LG_A_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-11_LG_A_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-21_LG_A_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-21_LG_B_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-21_LG_P_PNG/" -t 10.0 --clean
python3 analyze_cli.py -p 6 "${dataFolder}/2024-10-21_LG_G_PNG/" -t 10.0 --clean

#python3 analyze_cli.py -o 2024-09-24_LG_C_PNG_MetroInv_3.npy -p 6 ${dataFolder}2024-09-24_LG_C_PNG/ -t 3.0 --clean
#python3 analyze_cli.py -o 2024-09-25_LG_A_PNG_MetroInv_3.npy -p 6 $dataFolder2024-09-25_LG_A_PNG/ -t 3.0 --clean
