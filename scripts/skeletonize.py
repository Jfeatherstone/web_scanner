"""
This is an example script on how you might use the library
to analyze a dataset from the command line.

Usage
-----

python3 eg_skeletonize.py <data_path>

Use the --help flag for more information.
"""

import numpy as np

import os
import pickle
import argparse

# Skeletor needs to be installed for this to work, as that is where the
# skeletonization methods are implemented. The source code for this
# can be found at:
# https://github.com/Jfeatherstone/skeletor

import skeletor.skeleton as sk

# This script file is located in its own directory, so just
# to be safe, we add the parent directory (not needed if the package
# is installed through pip).
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# This is to avoid issues with pickle.
# Not sure what exactly is recursive that we are saving, but...
sys.setrecursionlimit(50000)

from web_scanner import loadPointCloud

SKELETONIZATION_METHODS = {'medial': sk.MedialThinningSkeleton,
                           'octree': sk.Octree,
                           'adaptive_octree': sk.AdaptiveOctree,
                           'contraction': sk.LaplacianContractionSkeleton}

# These are kwargs I have manually chosen for the web datasets
SKELETON_KWARGS = {}

SKELETON_KWARGS['medial'] = {'imageMaxDim': 2000,
                             'kernelSize': 5,
                             'minPointsPerPixel': 0
                             }

SKELETON_KWARGS['octree'] = {'nBoxes': 10000
                            }

SKELETON_KWARGS['adaptive_octree'] = {'nBoxes': 50000,
                                      'maxPointsPerBox': 0.005
                                     }

SKELETON_KWARGS['contraction'] = {'initialAttraction': 5,
                                  'initialContraction': 1,
                                  'maxContraction': 32,
                                  'contractionAmplificationFactor': 2,
                                  'maxIterations': 20,
                                  }

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(dest='inputPath', type=str)

    parser.add_argument('-d', dest='outputDir', type=str, help='Output directory for the data', default='./')
    parser.add_argument('-oe', dest='outputExtension', type=str, help='Extra text to add at the end of the ouput name', default='')
    parser.add_argument('-m', dest='method', type=str, help=f'Method to use for skeletonization; options are: {list(SKELETONIZATION_METHODS.keys())}', default='adaptive_octree')
    parser.add_argument('--slim', dest='slim', action='store_true', help='Reduce output file size (significantly) by not including original point data.', default=False)

    args = parser.parse_args()

    assert args.method in list(SKELETONIZATION_METHODS.keys()), \
            f'Invalid skeletonization method provided: {args.method.lower()}; see --help for more info.'

    print('')
    print('Running skeletonization with options:')

    print(f'Method: {args.method.lower()}')
    for k,v in SKELETON_KWARGS[args.method.lower()].items():
        print(f'{k}: {v}')
    print('')

    # Load in the data (most formats are fine; see loadPointCloud for more
    # info
    data = loadPointCloud(args.inputPath, metadata=True)
    # Try and get the metadata too (only available if input path is an
    # h5 file)
    if len(data) == 2:
        points, metadata = data
    else:
        points = data
        metadata = {}

    # Call the skeletonization method with the preset kwargs
    skeleton = SKELETONIZATION_METHODS[args.method.lower()](points, **SKELETON_KWARGS[args.method.lower()])
    skeleton.generateSkeleton()

    # Assign the metadata, so it is saved
    if len(metadata) > 0:
        print('Attaching metadata from point cloud:')
        for k,v in metadata.items():
            print(f'{k}: {v}')

        print('')
    skeleton.pointCloudMetadata = metadata

    # The points can be quite large (~1GB for a large dataset) so we give
    # the option to drop them from the saved file to save space.
    if args.slim:
        skeleton.points = None

    # Generate the output name based on the input file name
    baseFileName = os.path.basename(args.inputPath)
    # Remove extension
    noExtensionFileName = '.'.join(baseFileName.split('.')[:-1])

    # Add method text to name
    outputName = f'{noExtensionFileName}_{args.method.lower()}'
    # Add extra bit if included
    if len(args.outputExtension) > 0:
        outputName += f'_{args.outputExtension}'

    outputPath = os.path.join(args.outputDir, f'{outputName}.pickle')
    print(f'Saving file as: {outputPath}')

    with open(outputPath, 'wb') as f:
        pickle.dump(skeleton, f)
