#!/usr/bin/env python3
import numpy as np

import argparse
import os
import pandas as pd


# This script file is located in its own directory, so just
# to be safe, we add the parent directory (not needed if the package
# is installed through pip).
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_scanner import loadPointCloud

POINT_CLOUD_FORMATS = ['npy', 'csv', 'pcd', 'h5']

if __name__ == '__main__':  
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='inputPath', type=str)
    parser.add_argument(dest='outputPath', type=str)

    args = parser.parse_args()
    
    inputExt = args.inputPath.split('.')[-1].lower()
    outputExt = args.outputPath.split('.')[-1].lower()

    if inputExt == outputExt:
        raise Exception('Input format is the same as output extension.')

    print(f'Converting from {inputExt} to {outputExt}')

    # Read in data
    if inputExt not in POINT_CLOUD_FORMATS:
        raise Exception(f'Unsupported input format: {inputExt}')

    rawData = loadPointCloud(args.inputPath)

    
    # Write to new format
    if outputExt == 'csv':
        np.savetxt(args.outputPath, rawData)

    elif outputExt == 'npy':
        with open(args.outputPath, 'wb') as f:
            np.save(f, rawData)

    else:
        import pyntcloud
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(rawData)

        pyntPCD = pyntcloud.PyntCloud.from_instance("open3d", pcd)

        pyntPCD.to_file(args.outputPath)
