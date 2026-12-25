import numpy as np


def shared_path_gradient_accumulation(leaves: list, operations: list, output_id: str) -> dict:
    """
    Returns a dictionary of reachable leaf IDs and their float gradients.
    """
    leaf_values = {leaf["id"]: np.float64(leaf["value"]) for leaf in leaves}
    op_map = {op["id"]: op for op in operations}

    # 1. Iterative post-order DFS from output_id to collect reachable nodes
    #    and build a valid forward topological order of reachable operations.
    visited = set()
    reachable_leaves = set()
    topo_ops = []
    stack = [(output_id, False)]

    while stack:
        node_id, expanded = stack.pop()
        if expanded:
            topo_ops.append(node_id)
            continue
        if node_id in visited:
            continue
        visited.add(node_id)

        if node_id in leaf_values:
            reachable_leaves.add(node_id)
        else:
            stack.append((node_id, True))
            for parent_id in op_map[node_id]["parents"]:
                if parent_id not in visited:
                    stack.append((parent_id, False))

    # 2. Forward pass: evaluate reachable operations in dependency order.
    values = {leaf_id: leaf_values[leaf_id] for leaf_id in reachable_leaves}
    for op_id in topo_ops:
        op = op_map[op_id]
        op_type = op["op"]
        parents = op["parents"]

        if op_type == "add":
            values[op_id] = np.float64(values[parents[0]] + values[parents[1]])
        elif op_type == "mul":
            values[op_id] = np.float64(values[parents[0]] * values[parents[1]])
        elif op_type == "tanh":
            values[op_id] = np.float64(np.tanh(values[parents[0]]))
        else:
            raise ValueError(f"Unsupported operation: {op_type}")

    # 3. Backward pass: accumulate reverse-mode gradients across every parent slot.
    grads = {node_id: np.float64(0.0) for node_id in visited}
    grads[output_id] = np.float64(1.0)

    for op_id in reversed(topo_ops):
        upstream = grads[op_id]
        op = op_map[op_id]
        op_type = op["op"]
        parents = op["parents"]

        if op_type == "add":
            grads[parents[0]] += upstream
            grads[parents[1]] += upstream
        elif op_type == "mul":
            p0, p1 = parents[0], parents[1]
            grads[p0] += upstream * values[p1]
            grads[p1] += upstream * values[p0]
        elif op_type == "tanh":
            p0 = parents[0]
            out_val = values[op_id]
            grads[p0] += upstream * (np.float64(1.0) - out_val * out_val)

    # 4. Return reachable leaf gradients in original leaf order.
    return {
        leaf["id"]: float(grads[leaf["id"]])
        for leaf in leaves
        if leaf["id"] in reachable_leaves
    }