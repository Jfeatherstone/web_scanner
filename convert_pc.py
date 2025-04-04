#!/usr/bin/env python3
import numpy as np

import argparse
import os
import pandas as pd

import open3d as o3d

POINT_CLOUD_FORMATS = ['npy', 'csv', 'pcd']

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
    if inputExt == 'csv':
        rawData = np.genfromtxt(args.inputPath, delimiter=',')
        
    elif inputExt == 'npy':
        with open(args.inputPath, 'rb') as f:
            rawData = np.load(f)

    elif inputExt == 'pcd':
        rawData = np.asarray(o3d.io.read_point_cloud(args.inputPath).points)
    
    else:
        raise Exception(f'Unsupported input format: {inputExt}')

    
    # Write to new format
    if outputExt == 'csv':
        np.savetxt(args.outputPath, rawData)

    elif outputExt == 'npy':
        with open(args.outputPath, 'wb') as f:
            np.save(f, rawData)

    elif outputExt == 'pcd':
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(rawData)

        o3d.io.write_point_cloud(args.outputPath, pcd)
