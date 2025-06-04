#!/usr/bin/env python3
import numpy as np

import argparse
import os
import sys
import pandas as pd

import open3d as o3d

# This script file is located in its own directory, so just
# to be safe, we add the parent directory (not needed if the package
# is installed through pip).
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_scanner import animateGeometries

POINT_CLOUD_FORMATS = ['npy', 'csv', 'pcd']

# Can be gif or mp4
DEFAULT_OUTPUT_TYPE = 'gif'

if __name__ == '__main__':  
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='inputPath', type=str)
    parser.add_argument('-o', dest='outputPath', type=str, default=None)
    parser.add_argument('-d', dest='outputDir', type=str, default='')
    parser.add_argument('-f', dest='overwrite', action='store_const', default=False)

    args = parser.parse_args()

    # If we are explicitly given a name, we use that, and otherwise
    # generate one from the input name
    if args.outputPath is not None:
        outputExt = args.outputPath.split('.')[-1].lower()

        if not (outputExt in ['gif', 'mp4']):
            outputName = args.outputPath + '.' + DEFAULT_OUTPUT_TYPE
        else:
            outputName = args.outputPath
    else:
        outputName = '.'.join(args.inputPath.split('/')[-1].split('.')[:-1]) + '.' + DEFAULT_OUTPUT_TYPE

    outputPath = os.path.join(args.outputDir, outputName)

    print(f'Generating gif for: {args.inputPath}')
    print(f'Output file: {outputPath}')

    if os.path.exists(outputPath) and not args.overwrite:
        print('Warning, output file already exists! Ending...\n')
        sys.exit()
 
    inputExt = args.inputPath.split('.')[-1].lower()
    # Read in data
    if inputExt == 'csv':
        rawData = np.genfromtxt(args.inputPath, delimiter=',')
        
    elif inputExt == 'npy':
        with open(args.inputPath, 'rb') as f:
            rawData = np.load(f)

    elif inputExt == 'pcd':
        rawData = np.asarray(o3d.io.read_point_cloud(args.inputPath).points)
    
    else:
        raise Exception(f'Unsupported input format: {inputExt}')

    pcd = o3d.geometry.PointCloud()
    # Reorder the dimensions, so that way the data is rightside-up
    # If you use this for different data, you might want to change this
    pcd.points = o3d.utility.Vector3dVector(rawData[:,[0,2,1]])
    # Make points black
    pcd.paint_uniform_color((0, 0, 0))

    # Most of these kwargs are just chosen manually, to make the animation
    # look reasonable. Feel free to change parameters below the first
    # line as needed.
    animateGeometries([pcd], outputPath, endAutomatically=True,
                      rotationSpeed=8, maxFrames=300, zoom=0.75,
                      crop=True, pointSize=1)

    print(f'Saved as {outputPath}\n') 
