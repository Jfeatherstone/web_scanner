#!/bin/bash

# The folder that contains all of the data files
dataFolder="/home/jack/Workspaces/data/point_clouds/"

# The output folder should be given as a command line argument
# to this script. If left blank, the current directory will be used.
outputFolder=$1

# This will run the preprocessing for all datasets that are unprocessed
for dataset in $(ls $dataFolder); do
    echo $dataset
    python3 gen_pc_gif.py -d "$outputFolder" "$dataFolder/$dataset" 
done
