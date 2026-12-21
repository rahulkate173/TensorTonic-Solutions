def ordinal_encoding(values: list, ordering: list) -> list:
    """
    Returns the ordinal index of every input value.
    """
    # Write code here
    map = {val:idx for idx,val in enumerate(ordering)}
    output = [map[val] for val in values]
    return output 