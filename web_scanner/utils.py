import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

import open3d as o3d
import colour

from PIL import Image
import cv2

def loadPointCloud(path, name=None, intensity=False, metadata=False, downsample=1):
    """
    Load a point cloud from a file.

    This method is pretty much equivalent to any standard point cloud
    reading method (eg. `PyntCloud.from_file()`) except that it
    gives the option of reading h5 files with the specific formatting
    that I use in this project.

    So essentially if you aren't using h5 files, feel free to use any
    other file reading method.

    Parameters
    ----------
    path : str
        Path to the point cloud file.

        Acceptable filetypes are:
            npy, csv, pcd, ply, h5 

    name : str, optional
        The name of the dataset if using an h5 file. If there is only
        a single dataset available in the file, this will be used
        regardless of the provided value (though a warning will be
        shown if the name does not match this value).

        Otherwise, the precedence of names will be:
            1. 'dual'
            2. 'clean'
            3. 'raw'

    intensity : bool
        Whether to load the intensity data at each point as well as the
        coordinates of the points. Only applies to h5 files that have
        this intensity information available.

    metadata : bool
        Whether to load the metadata for the scan alongside the points
        (and possibly the intensity data). Only applies to h5 files that
        have this metadata information available.

    downsample : int
        The integer factor by which to downsample the points.

        If intensity information is available, the least intense points
        will be removed. Otherwise, downsampling will be done randomly.

    Returns
    -------

    pointsArr : numpy.ndarray[N,3]

    intensityArr : numpy.ndarray[N], optional

    metadata : dict, optional
    """

    extension = path.split('.')[-1]

    intensityArr = None
    pointsArr = None

    if extension == 'csv':
        pointsArr = np.genfromtxt(path, delimiter=',')
        
    elif extension == 'npy':
        with open(path, 'rb') as f:
            pointsArr = np.load(f)

    elif extension == 'h5':
        import h5py
        with h5py.File(path) as f:

            # For this project, the h5 structure should always be:
            #   <something>/points
            # so we can look for what options we have.
            availableDatasets = list(f.keys())

            # Find which have an (N,3) array as a subelement
            usableDatasets = []
            for k in availableDatasets:
                ds = f.get(f'{k}/points', None)
                if hasattr(ds, '__iter__') and len(ds.shape) == 2 and ds.shape[-1] == 3:
                    usableDatasets += [k]

            # If we have no options, raise an error
            if len(usableDatasets) == 0:
                raise Exception('No points-like datasets contained in this file!')

            else:
                selectedDataset = None

                # If we have multiple options, we should first check if
                # the desired name is here
                if name is not None and name in usableDatasets:
                    selectedDataset = usableDatasets[0]

                # Print a warning if the desired dataset isn't available
                if name is not None and name not in usableDatasets:
                    print(f'Warning: user-provided dataset ({name}) is not among available datasets ({usableDatasets})')

                # If not, we take the first available dataset according
                # to level of processing (ie. dual > clean > raw)
                defaultOrder = ['dual', 'clean', 'raw']
                for d in defaultOrder:
                    if d in usableDatasets:
                        selectedDataset = d
                        break
            
            if selectedDataset is None:
                raise Exception('No usable dataset found')

            pointsArr = f[f'{selectedDataset}/points'][:]

            if intensity:
                intensityArr = f[f'{selectedDataset}/intensity'][:]

            if metadata:
                metadataDict = dict(f[f'{selectedDataset}/points'].attrs)


    elif extension == 'ply' or extension == 'pcd':
        # Pynt cloud can also read other file types, but I only
        # use it for these two because it is a more specialized
        # library and I'd rather not require it unless you specifically
        # want these file types.
        import pyntcloud
        cloud = pyntcloud.PyntCloud.from_file(path)
        pointsArr = np.array(cloud.points)
    else:
        raise Exception(f'Unsupported filetype: {extension}')

    # Downsample the point cloud if requested
    if downsample > 1:
        # If we have intensity info, we remove the lowest intensity
        # points
        if hasattr(intensityArr, '__iter__'):
            order = np.argsort(intensityArr)[::-1]
            numPointsToKeep = int(len(intensityArr) / downsample)
            pointsArr = pointsArr[order[:numPointsToKeep]]
            intensityArr = intensityArr[order[:numPointsToKeep]]

        else:
            # Otherwise, we just randomly downsample
            order = np.arange(pointsArr.shape[0])
            np.random.shuffle(order)

            pointsArr = pointsArr[order][::downsample]

    # Return the point cloud if we have any format except h5
    if extension != 'h5':
        return pointsArr 

    else:
        # If we have an h5 file, we might have to return multiple
        # things, so we have to check.
        returnList = [pointsArr]
        
        if intensity:
            returnList += [intensityArr]

        if metadata:
            returnList += [metadataDict]

        # If we are only returning the points, we should shed
        # the extra dimension
        return tuple(returnList) if len(returnList) > 1 else returnList[0]


def generateMovie(images, outputFile='output.mp4', fps=30, progressBar=False):
    """
    Parameters
    ----------
    images : str or list(str) or list(numpy.ndarray[H,W])
        Collection of images to be saved as a movie. Can be
        passed in several different ways:

            str : If the path to a directory is given, all of the images
            (defined by having any of the `IMAGE_EXTENSIONS`) will be saved
            in alphabetical order.

            list(str) : If a list of strings is given, they will assumed
            to be the paths to a series of images, which will be saved
            according to the ordering of the list.

            list(numpy.ndarray[H,W]) : Otherwise, a list of image data can
            be passed directly (not recommended, will use a lot of memory).
    """
    h, w = checkImageType(images[0]).shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(outputFile, fourcc, fps, (w, h))

    for image in tqdm(images) if progressBar else images:
        video.write(cv2.cvtColor(checkImageType(image), cv2.COLOR_RGB2BGR))

    video.release()

def visualizePointClouds(points, color=None):
    """
    Visualize point cloud(s).

    If 3D, uses Open3D, if 2D, uses MPL.

    Parameters
    ----------
    points : list of numpy.ndarray[N,d]
        The list of point clouds to show.

    color : [str, list of str]
        The color to show the point clouds in. Can provide a
        separate value for each point cloud, or the same for
        all. By default, will use matplotlib's tableau colors.
    """
    numPointClouds = len(points)
    d = np.shape(points[0])[-1]

    colorArr = None

    if type(color) is str:
        colorArr = [color]*numPointClouds
    elif hasattr(color, '__iter__') and len(color) == numPointClouds:
        colorArr = color
    else:
        colorArr = list(mpl.colors.TABLEAU_COLORS.values())

    # For 2D, use mpl
    if d == 2:
        for i in range(numPointClouds):
            plt.scatter(*points[i].T, c=colorArr[i%len(colorArr)])
        plt.show()
        return

    # For 3D, use open3d, since it is much faster and more
    # user friendly than mpl
    if d == 3:
        # Create Open3D point cloud objects
        pointCloudArr = []
        for i in range(numPointClouds):
            assert len(np.shape(points[i])) == 2, f'Invalid point cloud passed at index {i} with shape: {np.shape(points[i])}'
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points[i])
            pcd.paint_uniform_color(colour.Color(colorArr[i % len(colorArr)]).rgb)

            pointCloudArr.append(pcd)

        global currentGeometry, allVisible
        currentGeometry = 0
        allVisible = False

        def cycleGeometryLeft(vis):
            """
            """
            global currentGeometry, allVisible
            if not allVisible:
                vis.remove_geometry(pointCloudArr[currentGeometry], False)
                currentGeometry = (currentGeometry - 1) % len(pointCloudArr)
                vis.add_geometry(pointCloudArr[currentGeometry], False)

        def cycleGeometryRight(vis):
            """
            """
            global currentGeometry, allVisible
            if not allVisible:
                vis.remove_geometry(pointCloudArr[currentGeometry], False)
                currentGeometry = (currentGeometry + 1) % len(pointCloudArr)
                vis.add_geometry(pointCloudArr[currentGeometry], False)

        def toggleAllGeometries(vis):
            """
            """
            global currentGeometry, allVisible
            if allVisible:
                for g in pointCloudArr:
                    vis.remove_geometry(g, False)
                vis.add_geometry(pointCloudArr[currentGeometry], False)
            else:
                for g in pointCloudArr:
                    vis.remove_geometry(g, False)
                for g in pointCloudArr:
                    vis.add_geometry(g, False)

            allVisible = not allVisible

        keyCallbacks = {}
        if numPointClouds > 1:
            keyCallbacks[ord("A")] = cycleGeometryLeft
            keyCallbacks[ord("D")] = cycleGeometryRight
            keyCallbacks[ord("W")] = toggleAllGeometries

        o3d.visualization.draw_geometries_with_key_callbacks([pointCloudArr[0]], keyCallbacks)

def visualizeGumfootedThreads(points, traps):
    """
    Parameters
    ----------
    points : numpy.ndarray[N,3]

    traps : numpy.ndarray[M,2,3]
        M pairs of points defining the gumfooted lines.
    """

    # Will always be 3d, since webs are 3d
    pointCloud = o3d.geometry.PointCloud()
    pointCloud.points = o3d.utility.Vector3dVector(points)

    # Create line objects
    lineSet = o3d.geometry.LineSet()
    lineSet.points = o3d.utility.Vector3dVector(traps.reshape((np.prod(traps.shape[:2]), traps.shape[-1])))
    lineSet.lines = o3d.utility.Vector2iVector([[2*i,2*i+1] for i in range(len(traps))])
    lineSet.colors = o3d.utility.Vector3dVector(np.array([[1, 0, 0] for _ in range(len(traps))]))

    o3d.visualization.draw_geometries([pointCloud, lineSet])


def animateGeometries(geometries, outputFile=None, rotationSpeed=5, maxFrames=None, fps=30, pointSize=7, lineWidth=5, zoom=0.8, backgroundColor=[1,1,1], crop=False, cropPadding=10, outputFormat='gif', endAutomatically=True):
    """
    Create an animation of a set of geometries rotating.

    Uses Open3D as the graphical framework.

    Parameters
    ----------
    geometries : list(open3d.geometry.Geometry)
        The list of geometries to draw, eg. point clouds, line sets, etc.

    outputFile : str or None
        The name of the animation file that will be saved. If it includes
        an (acceptable) extension, the output type will be automatically
        chosen; otherwise, the output format will be set by the
        kwarg `outputFormat`.

        If `None`, no file will be saved, the animation will just be
        played.

    rotationSpeed : int
        The speed of the rotation during the animation.

    maxFrames : int or None
        The total number of frames to save; if `None`, no limit will
        be applied.

        Note that I can't figure out how to exit a window automatically,
        so the window itself will continue existing until the user manually
        presses 'q', but no more than `maxFrames` will actually be saved.

    fps : int
        The frames per second of the output animation.

    pointSize : float
        The size of points for point clouds.

    lineWidth : float
        The width of lines for line sets (WIP).

    zoom : float
        The zoom setting for the view.

    backgroundColor : [float, float, float]
        The background color for the animation.

    crop : bool
        Whether to crop the animation to a minimal window size (plus
        padding) that only includes pixels that actually change
        during the animation.

    cropPadding : int
        The amount of padding to add around the animation if
        `crop=True`.

    outputFormat : 'gif' or 'mp4'
        The output format for the animation. Overridden if an extension is
        directly included in the file name (`outputFile`).
        
    """
    # Import these here since they are needed in the rest of this file
    # and this is sortof a debug method
    import cv2
    from PIL import Image
    import open3d as o3d

    ALLOWED_FORMATS = ['gif', 'mp4']

    if outputFile is not None:
        # Try to infer the output format from the file name
        potentialExtension = outputFile.split('.')[-1].lower()
        if potentialExtension in ALLOWED_FORMATS:
            outputFormat = potentialExtension
            fullOutputPath = outputFile
        else:
            # Otherwise, we have to append whatever the provided extension is
            outputFormat = outputFormat.lower()

            # But first make sure the provided format is allowed
            if outputFormat not in ALLOWED_FORMATS:
                raise Exception(f'Invalid output format specified: {outputFormat}; available options are {ALLOWED_FORMATS}.')

            fullOutputPath = f'{outputFile}.{outputFormat}'

    images = []
    #initialRotation = (0, 90)

    def update_view(vis):

        opt = vis.get_render_option()
        opt.background_color = np.asarray(backgroundColor)

        vis.get_render_option().point_size = pointSize
        vis.get_render_option().line_width = lineWidth

        ctr = vis.get_view_control()

        ctr.rotate(rotationSpeed, 0)
        ctr.set_zoom(zoom)

        if outputFile is not None and (maxFrames is None or len(images) < maxFrames):
            image = (np.array(vis.capture_screen_float_buffer(False))*255).astype(np.uint8)
            images.append((image).astype(np.uint8))
       
        if endAutomatically and len(images) >= maxFrames:
            vis.register_animation_callback(None)
            vis.destroy_window()

        return False

    o3d.visualization.draw_geometries_with_animation_callback(geometries,
                                                              update_view)

    if outputFile is None:
        return


    if crop:
        # If we want to crop, we should see if there are any pixels that only
        # ever take on the value of the background color
        usedPixels = np.sum(np.array(images) - np.array(backgroundColor)*255, axis=0)
        usedPixels = np.sum(usedPixels**2, axis=-1)

        usedIndices = np.array(np.where(usedPixels > 1e-8))
        cropBounds = [max(np.min(usedIndices[0])-cropPadding, 0),
                      min(np.max(usedIndices[0])+cropPadding, images[0].shape[0]),
                      max(np.min(usedIndices[1])-cropPadding, 0),
                      min(np.max(usedIndices[1])+cropPadding, images[0].shape[1])]

    else:
        cropBounds = [0, images[0].shape[0], 0, images[0].shape[1]]

    for i in range(len(images)):
        images[i] = images[i][cropBounds[0]:cropBounds[1],cropBounds[2]:cropBounds[3]]

    if outputFormat == 'mp4':
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(fullOutputPath, fourcc, fps, (images[0].shape[1], images[0].shape[0]))

        for image in images:
            video.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

        video.release()

    if outputFormat == 'gif':
        for i in range(len(images)):
            images[i] = Image.fromarray(images[i])

        images[0].save(fullOutputPath, save_all=True, append_images=images[1:], loop=0, duration=int(1/fps*1e3))

