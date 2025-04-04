#!/bin/bash

# The folder that contains all of the data folders/files
dataFolder="/bucket/BandiU/Jack/data/scans"
# If the folder is None, then the parent directory of
# the input folder will be used. The only time I would
# recommend specifying this is if you are running on
# deigo since bucket is mounted as read-only.
outputFolder="None"

# This will run the preprocessing for all datasets that are unprocessed
for dataset in $(python3 dataset_status.py $dataFolder --list-unprocessed); do
    echo $dataset
    python3 preprocess_cli.py -p 6 -o $outputFolder $dataset
done
