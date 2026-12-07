import sympy as sp


def _translation(delta: sp.Symbol, axis: int)-> sp.Matrix:
    """Return a 4x4 homogeneous translation matrix along the specified axis index."""
    mat = sp.eye(4)
    mat[axis, 3] = delta
    return mat

def tx(delta: sp.Symbol)-> sp.Matrix:
    """Return a 4x4 homogeneous transformation matrix for translation along the X-axis."""
    return _translation(delta, 0)

def tz(delta: sp.Symbol)-> sp.Matrix:
    """Return a 4x4 homogeneous transformation matrix for translation along the Z-axis."""
    return _translation(delta, 2)

def rz(theta: sp.Symbol)-> sp.Matrix:
    """Return a 4x4 homogeneous transformation matrix for rotation around the Z-axis."""
    mat = sp.eye(4)
    mat[:3, :3] = sp.rot_axis3(theta)
    return mat
