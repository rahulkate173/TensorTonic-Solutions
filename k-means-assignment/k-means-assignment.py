import numpy as np 
def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """
    # Write code here
    points , centriods = np.asarray(points),np.asarray(centroids)
    output_dir = []
    for i in range(points.shape[0]):
        point = points[i]
        values = []
        for j in range(centriods.shape[0]):
            centriod = centroids[j]
            val = np.linalg.norm(point-centriod)
            values.append(val)
        output_dir.append(int(np.argmin(values)))
            
    return output_dir