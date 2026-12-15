"""Foot-part gap lower bound as one Warp kernel (same bound as common.reused_foot_gap).

On an Apple GPU mjlab keeps the env tensors on the CPU, where the torch version of this bound is the
largest cost of a step. This kernel reads the simulation's own arrays on the device and writes one
gap per world.
"""
import numpy as np
import warp as wp

# The Metal backend stalls the whole machine if a kernel loop never ends (it froze this Mac on
# 2026-12-11). Every loop here is bounded twice: by MAX_VERTICES in the code, and by the backend's
# own loop limit, which makes a thread leave a loop and report an error instead of spinning.
MAX_VERTICES = 2048
wp.set_module_options({'enable_backward': False, 'metal_loop_limit': 4 * MAX_VERTICES})


@wp.func
def column(m: wp.mat33, j: int):
    return wp.vec3(m[0, j], m[1, j], m[2, j])


@wp.func
def extent(vertices: wp.array2d[wp.vec3], count: int, part: int, rotation: wp.mat33, axis: wp.vec3):
    """(min, max) over the part's vertices of (rotation @ v) . axis."""
    local = wp.transpose(rotation) @ axis
    low = float(1.0e9)
    high = float(-1.0e9)
    for v in range(wp.min(wp.max(count, 0), MAX_VERTICES)):
        value = wp.dot(vertices[part, v], local)
        low = wp.min(low, value)
        high = wp.max(high, value)
    return wp.vec2(low, high)


@wp.func
def frame_bound(vertices: wp.array2d[wp.vec3], counts: wp.array[int], first: int, second: int,
                rotation_a: wp.mat33, rotation_b: wp.mat33, delta: wp.vec3, frame: wp.mat33):
    total = float(0.0)
    for j in range(3):
        axis = column(frame, j)
        a = extent(vertices, counts[first], first, rotation_a, axis)
        b = extent(vertices, counts[second], second, rotation_b, axis)
        shift = wp.dot(delta, axis)
        separated = wp.max(wp.max(a[0] - b[1] - shift, b[0] - a[1] + shift), 0.0)
        total += separated * separated
    return wp.sqrt(total)


@wp.kernel
def foot_gap(geom_xmat: wp.array2d[wp.mat33], geom_xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33],
             body: int, geoms: wp.array[int], vertices: wp.array2d[wp.vec3], counts: wp.array[int],
             centroids: wp.array[wp.vec3], pair_first: wp.array[int], pair_second: wp.array[int],
             gap: wp.array[float]):
    world = wp.tid()
    body_frame = xmat[world, body]
    result = float(1.0e9)
    for pair in range(4):
        first = pair_first[pair]
        second = pair_second[pair]
        rotation_a = geom_xmat[world, geoms[first]]
        rotation_b = geom_xmat[world, geoms[second]]
        delta = geom_xpos[world, geoms[second]] - geom_xpos[world, geoms[first]]
        bound = frame_bound(vertices, counts, first, second, rotation_a, rotation_b, delta, body_frame)
        bound = wp.max(bound, frame_bound(vertices, counts, first, second, rotation_a, rotation_b, delta, rotation_a))
        bound = wp.max(bound, frame_bound(vertices, counts, first, second, rotation_a, rotation_b, delta, rotation_b))
        direction = delta + rotation_b @ centroids[second] - rotation_a @ centroids[first]
        direction = direction / wp.max(wp.length(direction), 1.0e-9)
        a = extent(vertices, counts[first], first, rotation_a, direction)
        b = extent(vertices, counts[second], second, rotation_b, direction)
        bound = wp.max(bound, wp.max(wp.dot(delta, direction) + b[0] - a[1], 0.0))
        result = wp.min(result, bound)
    gap[world] = result


class WarpFootGap:
    """Owns the device copies of the foot hulls and launches the kernel on the simulation's arrays."""

    def __init__(self, vertices, centroids, geoms, body, pairs, nworld, device):
        longest = max(len(v) for v in vertices)
        if longest > MAX_VERTICES or len(pairs) != 4 or len(vertices) != 4:
            raise ValueError('foot gap kernel expects 4 parts, 4 pairs and at most %d vertices each' % MAX_VERTICES)
        packed = np.zeros((len(vertices), longest, 3), dtype=np.float32)
        for part, points in enumerate(vertices):
            packed[part, :len(points)] = points
        self.device = device
        self.body = int(body)
        self.vertices = wp.array(packed, dtype=wp.vec3, device=device)
        self.counts = wp.array(np.asarray([len(v) for v in vertices], dtype=np.int32), device=device)
        self.centroids = wp.array(np.asarray(centroids, dtype=np.float32), dtype=wp.vec3, device=device)
        self.geoms = wp.array(np.asarray(geoms, dtype=np.int32), device=device)
        self.first = wp.array(np.asarray([p[0] for p in pairs], dtype=np.int32), device=device)
        self.second = wp.array(np.asarray([p[1] for p in pairs], dtype=np.int32), device=device)
        self.gap = wp.zeros(nworld, dtype=float, device=device)

    def __call__(self, geom_xmat, geom_xpos, xmat):
        wp.launch(foot_gap, dim=self.gap.shape[0], device=self.device, inputs=[
            geom_xmat, geom_xpos, xmat, self.body, self.geoms, self.vertices, self.counts,
            self.centroids, self.first, self.second], outputs=[self.gap])
        return self.gap.numpy()
