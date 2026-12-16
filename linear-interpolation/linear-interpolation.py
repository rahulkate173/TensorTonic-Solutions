def linear_interpolation(values: list) -> list:
    """
    Returns a copy with every missing value interpolated.
    """
    # Write code here
    for j in range(len(values)):
        if values[j] is None :
            left = j - 1
            right = j + 1
            while values[right] is None :
                right += 1
            values[j] = values[left] + ((j - left) / (right - left )) * (values[right] - values[left])

    return values 