def value_multiplication_node(left: dict, right: dict, output_id: str) -> dict:
    """
    Returns the node dictionary with id, data, grad, op, and parents.
    """
    l_d = left["data"]
    r_d = right["data"]
    oper = "*"
    parents = [left,right]
    grad = 0.0
    return {
        "id":output_id,"data":l_d*r_d,"grad":grad,"op":oper,"parents":parents
    }
