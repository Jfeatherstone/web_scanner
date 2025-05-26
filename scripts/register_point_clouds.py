import numpy as np

import open3d as o3d
import os

from point_cloud_registration import ICP, PlaneICP

import argparse
import difflib
from tqdm import tqdm

# This script file is located in its own directory, so just
# to be safe, we add the parent directory (not needed if the package
# is installed through pip).
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_scanner import contractPoints, loadPointCloud, AdaptiveOctree

def makeRt(T):
    """
    Generate the rotation and translation matrix from a 4x4
    transformation matrix.

    Originally from source code for point-cloud-registration library.
    """
    n = T.shape[0] - 1
    return T[0:n, 0:n], T[0:n, n]
    

def transformPoints(T, points):
    """
    Transform a set of points given a 4x4 transformation matrix.

    Originally from source code for point-cloud-registration library.
    """
    R, t = makeRt(T)
    return (R @ points.T).T + t


def savePointCloud(data, outputName, outputType='npy'):
    """
    """
    # Write to new format
    if 'csv' in outputType.lower():
        np.savetxt(outputName + '.csv', data)

    if 'npy' in outputType.lower():
        with open(outputName + '.npy', 'wb') as f:
            np.save(f, data)

    if 'pcd' in outputType.lower():
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(data)

        o3d.io.write_point_cloud(outputName + '.pcd', pcd)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(dest='pointCloud1', type=str, help='The path to the first input point cloud')
    parser.add_argument(dest='pointCloud2', type=str, help='The path to the second input point cloud')
    parser.add_argument('--save-all', dest='saveAll', action='store_true', default=False)

    args = parser.parse_args()
    
    # DEBUG
    downsample = 4

    dataArr = [args.pointCloud1, args.pointCloud2]

    # Load in the point clouds
    points = []
    # We also will try to load the intensity data of each point to use
    # as the mass during the laplacian contraction (ie. brighter pixels
    # have more influence on the contraction). If this info isn't available
    # we will just treat all points uniformly.
    intensity = []
    metadata = []

    for d in dataArr:
        res = loadPointCloud(d, intensity=True, metadata=True, downsample=downsample)

        # Try to load the intensity data if possible, otherwise just
        # use a static value
        if len(res) == 3:
            points.append(res[0])
            intensity.append(res[1])
            metadata.append(res[2])

        else:
            points.append(res)
            intensity.append(np.ones(len(res)))

    print(f'Loading data complete: [{len(points[0])}, {len(points[1])}]')
    if len(np.unique(intensity[0])) > 1:
        print(f'Found intensity data for point cloud 1')

    if len(np.unique(intensity[1])) > 1:
        print(f'Found intensity data for point cloud 2')
    
    # Step 1: Subtract off the minimum in each dimension for
    # each point cloud; this will roughly align the two scans.
    points[0] = points[0] - np.median(points[0], axis=0)
    points[1] = points[1] - np.median(points[1], axis=0)

    print(f'Step 1: Subtracted minimum from each dimension\n')

    print('Beginning ICP alignment of point clouds...')

    # Step 2: Perform iterative closest point (ICP) alignment of
    # the point clouds, finding the best rigid-body transformation
    # to align the two.
    # TODO: Move these parameters to top of script
    icp = PlaneICP(max_iter=100, max_dist=15, tol=1e-4)

    icp.set_target(points[0])
    transformMat = icp.align(points[1])

    # Now transform the points
    points[1] = transformPoints(transformMat, points[1])

    if args.saveAll:
        savePointCloud(points[0], 'registration_1_rigid_body')
        savePointCloud(points[1], 'registration_2_rigid_body')

    print(f'Step 2: Performed rigid body alignment (plane ICP)\n')

    print(f'Beginning contraction alignment of point clouds...')
    # Step 3: Deform the point clouds locally to line up with each
    # other using laplacian contraction.

    # There are many ways to do this, but we do it iteratively here,
    # alternating reference and point set
    repeats = 0
    # Strength of attraction to original points (preserves topology)
    attraction = 1
    # Strength of contraction to reference points (minimizes volume)
    contraction = 0.01
    maxPointsPerBox = 15000
    minPointsForContraction = 50
    tetherDistance = 1 # mm

    for i in range(repeats): 
        # We have to break up the point cloud since laplacian contraction
        # is very resource intensive with large numbers of points, plus
        # we don't expect long range interactions so we actually aren't
        # losing any information.
        octree1 = AdaptiveOctree(points[0], maxPointsPerBox=maxPointsPerBox, equalBoxes=True)
        # The second points act as reference points to the first
        # contraction (immovable points)
        octree1_reference = octree1.pairedOctree(points[1])

        newPoints1 = []
        for j in tqdm(range(len(octree1.boxes))):
            contractedPoints = octree1.boxes[j].points
            referencePoints = octree1_reference.boxes[j].points

            if len(contractedPoints) > minPointsForContraction:
                # Get the mass of each point from the intensity
                pointMasses = intensity[0][octree1.boxes[j].pointIndices].astype(np.float64)
                pointMasses /= np.max(pointMasses)

                contractedPoints = contractPoints(contractedPoints, referencePoints,
                                                 pointMasses=pointMasses,
                                                 attraction=attraction,
                                                 contraction=contraction,
                                                 tetherDistance=tetherDistance)

            newPoints1 += list(contractedPoints)

        octree2 = AdaptiveOctree(points[1], maxPointsPerBox=maxPointsPerBox, equalBoxes=True)
        octree2_reference = octree2.pairedOctree(points[0])

        newPoints2 = []
        for j in tqdm(range(len(octree2.boxes))):
            contractedPoints = octree2.boxes[j].points
            referencePoints = octree2_reference.boxes[j].points

            if len(contractedPoints) > minPointsForContraction:
                # Get the mass of each point from the intensity
                pointMasses = intensity[1][octree2.boxes[j].pointIndices].astype(np.float64)
                pointMasses /= np.max(pointMasses)

                contractedPoints = contractPoints(contractedPoints, referencePoints,
                                                 pointMasses=pointMasses,
                                                 attraction=attraction,
                                                 contraction=contraction,
                                                 tetherDistance=tetherDistance)

            newPoints2 += list(contractedPoints)

        points[0] = np.array(newPoints1)
        points[1] = np.array(newPoints2)

        print(f'Step 3: Completed contraction cycle {i+1}')

        if args.saveAll:
            savePointCloud(points[0], f'registration_1_contracted_step_{i+1}')
            savePointCloud(points[1], f'registration_2_contracted_step_{i+1}')

    print('Step 3: Completed all contraction cycles')

    # Save the final result with all of the metadata information
    datasetName1 = os.path.basename(args.pointCloud1)
    datasetName2 = os.path.basename(args.pointCloud2)

    # Find the overlapping part of the dataset names to get the joint
    # name.
    sm = difflib.SequenceMatcher(None, datasetName1, datasetName2)
    posA, posB, size = sm.find_longest_match(0, len(datasetName1), 0, len(datasetName2)) 
    # Arbitrary min size, but if it is less than this, probably it just
    # found garbage.
    if size > 2:
        outputFile = f'{datasetName1[posA:posA+size]}_dual.h5'
    else:
        outputFile = 'output.h5'

    # For h5, we actually use the same file, but just add the
    # cleaned points alongside the others
    with h5py.File(outputFile, 'a') as f:
        # All points combined
        ds = f.create_dataset('points', data=np.concatenate(points, axis=0))

        # Add new metadata from registration process
        ds.attrs["contracted"] = repeats > 0
        ds.attrs["contraction_repeats"] = repeats
        ds.attrs["attraction_strength"] = attraction
        ds.attrs["contraction_strength"] = contraction
        ds.attrs["contraction_max_points_per_box"] = maxPointsPerBox
        ds.attrs["contraction_tether_distance"] = tetherDistance

        # Copy the metadata from the old datasets
        metadataDS1 = f.create_dataset(f'metadata_1')

        metadataDS1.attrs["dataset_name"] = os.path.basename(args.pointCloud1)
        metadataDS1.attrs.update(metadata[0])

        metadataDS2 = f.create_dataset(f'metadata_2')

        metadataDS2.attrs["dataset_name"] = os.path.basename(args.pointCloud2)
        metadataDS2.attrs.update(metadata[1])
