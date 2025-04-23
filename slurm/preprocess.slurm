#!/bin/bash

#SBATCH -p compute
#SBATCH -t 01:00:00
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH --job-name=PreprocessScan
#SBATCH --mail-type ALL
#SBATCH --mail-user jack.featherstone@oist.jp

##############################################
# Script to preprocess a single dataset
# whose path is provided as a command-line
# argument.
#
# Example:
# sbatch preprocess.slurm /path/to/dataset
##############################################

# Make sure the following variables are set correctly before running!

# The folder to search for datasets, and where to move the
# processed files after completion
dataFolder="/bucket/BandiU/Jack/data/scans/"
preprocessScript="/bucket/BandiU/Jack/python/web_scanner/scripts/preprocess_cli.py"
# Make sure this is matching the slurm settings above
numCores=32

# Not recommended to edit below this line unless you know what you're
# doing.
###############################################

echo "Dataset directory: $1"
echo "Preprocess script: $preprocessScript"
echo ""

# Create a temporary directory for this job and save the name
tempdir=$(mktemp -d /flash/BandiU/jack_temp.XXXXXX)

echo "Created temporary directory: $tempdir"

# Enter the temporary directory
cd $tempdir

# Start conda
# Hide the output of this command, since it will generate some
# errors related to zsh, but conda will still be loaded
source /home/j/john-featherstone/.zshrc > /dev/null 2>&1
# Activate conda environment
conda activate 311

# Output the processed datasets in the current folder (and then we will
# copy them to bucket after).
outputFolder="./"

python3 $preprocessScript -p $numCores -o $outputFolder $1

# Copy our result back to Bucket. We use "scp" to copy the data 
# back as bucket isn't writable directly from the compute nodes.
echo "Copying files back to data folder:"
echo "$dataFolder"
echo ""

scp -r ./* "deigo:$dataFolder"

# Clean up by removing our temporary directory
echo "Cleaning up temporary directory"
rm -r $tempdir

echo ""
echo "Done!"
