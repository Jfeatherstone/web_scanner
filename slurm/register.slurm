#!/bin/bash

#SBATCH -p compute
#SBATCH -t 02:00:00
#SBATCH -c 1
#SBATCH --mem=128G
#SBATCH --job-name=AlignPC
#SBATCH --mail-type ALL
#SBATCH --mail-user jack.featherstone@oist.jp

##############################################
# Script to register (align) two point clouds
#
# Example:
# sbatch register.slurm /path/to/dataset1 /path/to/dataset2
#
# To edit the parameters of alignment, you should
# edit the python script file (path should be
# listed below as a variable).
##############################################

# Make sure the following variables are set correctly before running!

# The folder to search for datasets, and where to move the
# processed files after completion
dataFolder="/bucket/BandiU/Jack/data/point_clouds/"
registerScript="/bucket/BandiU/Jack/python/web_scanner/scripts/register_point_clouds.py"

# Not recommended to edit below this line unless you know what you're
# doing.
###############################################

echo "Script arguments: $@"
echo "Script: $registerScript"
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
conda activate pointcloud

# Output the processed datasets in the current folder (and then we will
# copy them to bucket after).

# Pass all arguments
python3 $registerScript $@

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
