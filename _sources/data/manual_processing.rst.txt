Manual processing
-----------------

While it would be ideal to have an algorithm that can clean the data systematically and without manual intervention, we've found that this just isn't possible. For more information about the different algorithms we've tried, particularly for *skeletonizing* the point clouds, see `this page <data/skeletonization>`_.

Instead, we do some minor cleaning and segmentation using the CloudCompare software and the included plugins. See `this page <tutorials/cloudcompare_setup>`_ for information on how to set up the software yourself. Below is a description of the manual procedure we following to clean each dataset.

Step 1: Outlier filter
----------------------

First, we use the built-in outlier filter in CloudCompare to remove points that have very few neighbors. Standard parameters for this are fine:

- Number of points to use for mean distance estimation: 6
- Standard deviation multiplier threshold: 1

Step 2: Manual cleaning
-----------------------

Next, we manually remove points that represent features not important to the structure of the web. There can be many different sources for these, but we list a few of the most common below:

- Scratches/blemishes on the enclosure can cause light to scatter through those defects. A common cause of this are fingerprints (even after wiping down the outside of the enclosure), which lead to small, circular point clouds within the web.
- Roughness around the edges of the support posts can cause noise in these areas.

This part of the cleaning process is the most subjective, though we take as much care as possible to remove only parts of the cloud that we are reasonably sure are noise. When working with the data, it may be a good idea to first look at the raw point clouds 
