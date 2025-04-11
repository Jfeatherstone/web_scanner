import numpy as np

import open3d as o3d
import os

from point_cloud_registration import ICP, PlaneICP

import argparse

# This script file is located in its own directory, so just
# to be safe, we add the parent directory (not needed if the package
# is installed through pip).
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web_scanner import contractPoints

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
    parser.add_argument('--save-all', dest='saveAll', action='store_const', default=False)

    args = parser.parse_args()

    dataArr = [args.pointCloud1, args.pointCloud2]

    # Load in the point clouds
    points = []

    for d in dataArr:
        if d.split('.')[-1] == 'csv':
            rawData = np.genfromtxt(d, delimiter=',')
            
        elif d.split('.')[-1] == 'npy':
            with open(d, 'rb') as f:
                rawData = np.load(f)

        elif d.split('.')[-1] == 'pcd':
            import open3d as o3d
            rawData = np.asarray(o3d.io.read_point_cloud(d).points)

        points.append(rawData)

    print(f'Loading data complete: [{len(points[0])}, {len(points[1])}]')
    
    # Step 1: Subtract off the minimum in each dimension for
    # each point cloud; this will roughly align the two scans.
    points[0] = points[0] - np.min(points[0], axis=0)
    points[1] = points[1] - np.min(points[1], axis=0)

    print(f'Step 1: Subtracted minimum from each dimension')

    # Step 2: Perform iterative closest point (ICP) alignment of
    # the point clouds, finding the best rigid-body transformation
    # to align the two.
    icp = PlaneICP(max_iter=150, max_dist=30, tol=1e-5)

    icp.set_target(points[0])
    transformMat = icp.align(points[1])

    # Now transform the points
    points[1] = transformPoints(transformMat, points[1])

    if args.saveAll:
        savePointCloud(points[0], 'registration_1_rigid_body')
        savePointCloud(points[1], 'registration_2_rigid_body')

    print(f'Step 2: Performed rigid body alignment (plane ICP)')

    # Step 3: Deform the point clouds locally to line up with each
    # other using laplacian contraction.

    # There are many ways to do this, but we do it iteratively here,
    # alternating reference and point set
    repeats = 5
    # Strength of attraction to original points (preserves topology)
    attraction = 1
    # Strength of contraction to reference points (minimizes volume)
    contraction = 1

    for i in range(repeats):
        contractedPoints1 = contractPoints(points[0], points[1],
                                           attraction=attraction,
                                           contraction=contraction)

        contractedPoints2 = contractPoints(points[1], points[0],
                                           attraction=attraction,
                                           contraction=contraction)

        points[0] = contractedPoints1
        points[1] = contractedPoints2

        print(f'Step 3: Completed contraction cycle {i+1}')

        if args.saveAll:
            savePointCloud(points[0], f'registration_1_contracted_step_{i+1}')
            savePointCloud(points[1], f'registration_2_contracted_step_{i+1}')

    print('Step 3: Completed all contraction cycles')

    savePointCloud(points[0], 'registration_1_final')
    savePointCloud(points[1], 'registration_2_final')
