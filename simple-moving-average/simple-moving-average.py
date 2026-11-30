import numpy as np 
def simple_moving_average(values: list, window_size: int) -> list:
    """
    Returns the mean of every complete sliding window.
    """
    assert len(values) >= 1 , "constraint not satisfied"
    mean_array = []
    # t = 0
    # while(t<window_size):
    #     mean_array.append(np.nan)
    #     t+=1
    # # here my t = windoe size 
    for i in range(len(values) - window_size + 1):
        mean_array.append(sum(values[i:i+window_size])/window_size)
    
    return mean_array
    pass