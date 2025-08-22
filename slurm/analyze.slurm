#!/bin/bash

#SBATCH -p compute
#SBATCH -t 03:00:00
#SBATCH -c 64
#SBATCH --mem=300G
#SBATCH --job-name=AnalyzeScan
#SBATCH --mail-type ALL
#SBATCH --mail-user jack.featherstone@oist.jp

##############################################
# Script to analyze a single dataset
# whose path is provided as a command-line
# argument.
#
# Example:
# sbatch analyze.slurm /path/to/dataset
##############################################

# Make sure the following variables are set correctly before running!

# The folder to search for datasets, and where to move the
# processed files after completion
dataFolder="/bucket/BandiU/Jack/data/point_clouds/"
analyzeScript="/bucket/BandiU/Jack/python/web_scanner/scripts/analyze_cli.py"
metadataScript="/bucket/BandiU/Jack/python/web_scanner/scripts/attach_metadata.py"
metadataFile="/bucket/BandiU/Jack/data/scans/Scanning Datasets.xlsx"

# Make sure this is matching the slurm settings above
numCores=64

# Not recommended to edit below this line unless you know what you're
# doing.
###############################################

echo "Analyze script arguments: $@"
echo "Analyze script: $analyzeScript"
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

# Use ruse to record resource usage
# See here: https://groups.oist.jp/scs/large-memory-partitions#useruse
module load ruse

# Output the processed datasets in the current folder (and then we will
# copy them to bucket after).

# Pass all arguments (ruse to measure how much memory/how many
# cores I am actually using)
ruse python3 $analyzeScript -p $numCores $@

# Now we try and add metadata from the experiment to the file
# There should only be a single h5 file in this directory, so we
# don't actually need to know what it is called
python3 $metadataScript $metadataFile ./*.h5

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
