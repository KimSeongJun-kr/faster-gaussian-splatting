from functools import lru_cache
from math import hypot
from typing import Any, Callable, NamedTuple, Optional, Sequence, Tuple

import torch
from torch.autograd.function import once_differentiable

from FasterGSCudaBackend import _C


# Version of the lens / rolling shutter projection that the compiled kernels implement, see lens_shutter.h
LENS_SHUTTER_VERSION: int = _C.LENS_SHUTTER_VERSION
_NO_LENS_SHUTTER = torch.empty(0)
_NO_VELOCITIES = torch.empty(0)
_CLIP_MARGIN = 0.15  # of the image size, as for the pinhole camera
_MAX_READOUT_POSITION = 0.5 + _CLIP_MARGIN


def distort_point(distortion: Sequence[float], x: float, y: float) -> Tuple[float, float]:
    """OpenCV rational model, normalized to normalized coordinates. `distortion` = (k1, k2, p1, p2, k3, k4, k5, k6)."""
    k1, k2, p1, p2, k3, k4, k5, k6 = distortion
    r_sq = x * x + y * y
    radial = (1 + r_sq * (k1 + r_sq * (k2 + r_sq * k3))) / (1 + r_sq * (k4 + r_sq * (k5 + r_sq * k6)))
    return (
        x * radial + 2 * p1 * x * y + p2 * (r_sq + 2 * x * x),
        y * radial + p1 * (r_sq + 2 * y * y) + 2 * p2 * x * y,
    )


def _growing_radius(distortion: Sequence[float], step: float, reached: Callable[[float, float], bool]) -> float:
    """Largest undistorted radius, in multiples of `step`, up to which the radial part keeps growing (with a slope
    above 0.1). The search ends where `reached(radius, distorted radius)`."""
    radial_part = (*distortion[:2], 0.0, 0.0, *distortion[4:])
    r, r_d = 0.0, 0.0
    while not reached(r, r_d):
        r_next = r + step
        r_d_next = distort_point(radial_part, r_next, 0.0)[0]
        if not r_d_next - r_d > 0.1 * step:
            break
        r, r_d = r_next, r_d_next
    return r


def undistort_point(
    distortion: Sequence[float], x: float, y: float, max_radius: Optional[float] = None,
) -> Tuple[float, float]:
    """Inverse of `distort_point` within the radius up to which the distortion grows (`max_radius`, found here if
    not given). Raises ValueError for points beyond it."""
    radius = hypot(x, y)
    if radius == 0.0:
        return 0.0, 0.0
    if max_radius is None:
        max_radius = _growing_radius(distortion, radius / 400, lambda r, r_d: r_d > 1.1 * radius)
    # bisection along the radius, then newton's method for the tangential part
    radial_part = (*distortion[:2], 0.0, 0.0, *distortion[4:])
    low, high = 0.0, max_radius
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if distort_point(radial_part, mid, 0.0)[0] < radius else (low, mid)
    u, v = x / radius * high, y / radius * high
    h = 1e-6
    for _ in range(20):
        x_d, y_d = distort_point(distortion, u, v)
        error_x, error_y = x - x_d, y - y_d
        if abs(error_x) + abs(error_y) < 1e-10:
            return u, v
        (x_u, y_u), (x_v, y_v) = distort_point(distortion, u + h, v), distort_point(distortion, u, v + h)
        j11, j12, j21, j22 = (x_u - x_d) / h, (x_v - x_d) / h, (y_u - y_d) / h, (y_v - y_d) / h
        det = j11 * j22 - j12 * j21
        if not det > 1e-3:
            break
        u += (j22 * error_x - j12 * error_y) / det
        v += (j11 * error_y - j21 * error_x) / det
        if hypot(u, v) > 1.01 * max_radius:
            break
    raise ValueError(f'distortion {tuple(distortion)} has no inverse at the normalized image point ({x:.3f}, {y:.3f})')


@lru_cache(maxsize=256)
def _lens_bounds(
    distortion: Tuple[float, ...], width: int, height: int,
    focal_x: float, focal_y: float, center_x: float, center_y: float,
) -> Tuple[float, float, float, float, float]:
    """(max_radius_sq, clip_left, clip_right, clip_top, clip_bottom) from the undistorted image."""
    n = 16
    image = [((i / n * width - center_x) / focal_x, (j / n * height - center_y) / focal_y)
             for i in range(n + 1) for j in range(n + 1)]
    border_radius = max(hypot(x, y) for x, y in image)
    max_radius = _growing_radius(distortion, border_radius / 400, lambda r, r_d: r_d > 1.1 * border_radius)
    points = []
    for x, y in image:
        try:
            points.append(undistort_point(distortion, x, y, max_radius))
        except ValueError:
            pass
    # Calibrations often end just before the image corners. Beyond the radius limit the distortion is continued
    # proportionally, so a few corner pixels without a ray of their own do no harm.
    if len(points) < 0.95 * len(image):
        raise ValueError(f'distortion {distortion} folds back inside the image: it has no inverse for '
                         f'{1 - len(points) / len(image):.0%} of it (use a fisheye model instead)')
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    margin_x, margin_y = _CLIP_MARGIN * (max(xs) - min(xs)), _CLIP_MARGIN * (max(ys) - min(ys))
    # the distortion is evaluated as far as it grows, at most a little beyond the image
    limit = 1.3 * max(hypot(x, y) for x, y in points)
    max_radius = _growing_radius(distortion, limit / 400, lambda r, _: r >= limit * (1 - 1e-9))
    return max_radius ** 2, min(xs) - margin_x, max(xs) + margin_x, min(ys) - margin_y, max(ys) + margin_y


def make_lens_shutter(
    width: int,
    height: int,
    focal_x: float,
    focal_y: float,
    center_x: float,
    center_y: float,
    near_plane: float,
    distortion: Sequence[float] = (),
    readout_time: float = 0.0,
    velocity: Sequence[float] = (0.0, 0.0, 0.0),
    angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
    vertical: bool = False,
    projection: str = 'jacobian',
    mid_time: float = 0.0,
) -> torch.Tensor:
    """`RasterizerSettings.lens_shutter` for one image.

    distortion: OpenCV coefficients (k1, k2, p1, p2[, k3[, k4, k5, k6]]).
    readout_time: seconds from the first to the last column (row if `vertical`), negative if read in the
        other direction.
    velocity, angular_velocity: motion of the camera in its own frame at the time of the view matrix, per second.
    projection: how the 2d covariance is obtained, both have exact projected positions.
        'jacobian': linearization of the full projection at the mean (one projection per primitive).
        'unscented': 7 projected sigma points as in 3DGUT, which also moves the 2d mean.
        Primitives with a sigma point close to the camera plane, with a mean more than 15% outside of the image or
        that move along with the readout at half its speed or faster fall back to 'jacobian', whose limits keep them from
        covering the image.
    mid_time: middle of the readout minus the time of the view matrix, in seconds.
    """
    if projection not in ('jacobian', 'unscented'):
        raise ValueError(f"projection must be 'jacobian' or 'unscented', got {projection!r}")
    distortion = tuple(float(d) for d in distortion)
    if len(distortion) > 8 and any(distortion[8:]):
        raise ValueError('only the first 8 OpenCV distortion coefficients are supported')
    distortion = (distortion + (0.0,) * 8)[:8]
    bounds = _lens_bounds(
        distortion, int(width), int(height), float(focal_x), float(focal_y), float(center_x), float(center_y))
    # the order is the one of struct LensShutter in rasterization/include/lens_shutter.h
    return torch.tensor([
        *distortion, *bounds, float(vertical), float(readout_time), float(mid_time),
        *(float(v) for v in velocity), *(float(w) for w in angular_velocity),
        _MAX_READOUT_POSITION, float(near_plane), float(projection == 'unscented'),
    ], dtype=torch.float32)


class RasterizerSettings(NamedTuple):
    w2c: torch.Tensor  # affine transformation from model/world space to view space
    cam_position: torch.Tensor  # camera position in world space
    bg_color: torch.Tensor  # background color in RGB format
    active_sh_bases: int  # number of spherical harmonics bases to use for color computation
    width: int  # width of the image plane in pixels
    height: int  # height of the image plane in pixels
    focal_x: float  # focal length in x direction in pixels
    focal_y: float  # focal length in y direction in pixels
    center_x: float  # x coordinate of the image center in pixels (positive -> right)
    center_y: float  # y coordinate of the image center in pixels (positive -> down)
    near_plane: float  # near clipping plane distance
    far_plane: float  # far clipping plane distance
    proper_antialiasing: bool  # whether to use proper antialiasing
    # lens distortion and rolling shutter from `make_lens_shutter`, None = pinhole camera with a global shutter
    lens_shutter: Optional[torch.Tensor] = None
    # world space velocity of every primitive (N, 3), None = all static. Moves them between the time of `w2c`
    # and their exposure under `lens_shutter`, without effect for a camera without one. Not differentiable
    velocities: Optional[torch.Tensor] = None

    def as_tuple(self) -> tuple:
        return (
            self.w2c,
            self.cam_position,
            self.bg_color,
            self.active_sh_bases,
            self.width,
            self.height,
            self.focal_x,
            self.focal_y,
            self.center_x,
            self.center_y,
            self.near_plane,
            self.far_plane,
            self.proper_antialiasing,
            _NO_LENS_SHUTTER if self.lens_shutter is None else self.lens_shutter,
            _NO_VELOCITIES if self.velocities is None else self.velocities,
        )


class _Rasterize(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        means: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        opacities: torch.Tensor,
        sh_coefficients_0: torch.Tensor,
        sh_coefficients_rest: torch.Tensor,
        densification_info: torch.Tensor,
        w2c: torch.Tensor,
        rasterizer_settings: RasterizerSettings,
    ) -> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]':
        (
            image, alpha, depth, surface_depth,
            primitive_buffers, tile_buffers, instance_buffers, bucket_buffers,
            n_instances, n_buckets, instance_primitive_indices_selector
        ) = _C.forward(
            means,
            scales,
            rotations,
            opacities,
            sh_coefficients_0,
            sh_coefficients_rest,
            # the explicit (differentiable) w2c replaces the settings copy,
            # which occupies the first as_tuple() slot
            w2c,
            *rasterizer_settings.as_tuple()[1:],
        )
        # the velocities are saved like the other inputs, which detects changes in place before the backward pass
        ctx.rasterizer_settings = rasterizer_settings._replace(velocities=None)
        ctx.buffer_state = (n_instances, n_buckets, instance_primitive_indices_selector)
        ctx.save_for_backward(
            image,
            depth,
            means,
            scales,
            rotations,
            opacities,
            sh_coefficients_rest,
            primitive_buffers,
            tile_buffers,
            instance_buffers,
            bucket_buffers,
            rasterizer_settings.velocities,
            w2c,
        )
        ctx.densification_info = densification_info
        ctx.mark_non_differentiable(densification_info)
        # Surface depth carries no gradient yet (forward only): it exists to let a
        # metric see the FIRST surface instead of the alpha-weighted mean. Marking
        # it explicitly keeps autograd from silently expecting a grad slot for it.
        ctx.mark_non_differentiable(surface_depth)
        return image, alpha, depth, surface_depth

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_image: torch.Tensor,
        grad_alpha: torch.Tensor,
        grad_depth: torch.Tensor,
        grad_surface_depth: torch.Tensor = None,   # forward-only output
    ) -> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, Optional[torch.Tensor], None]':
        # materialize_grads is enabled by default, so unused outputs arrive as
        # zero-filled tensors; the None guards are purely defensive.
        if grad_alpha is None:
            grad_alpha = torch.zeros_like(grad_image[:1])
        if grad_depth is None:
            grad_depth = torch.zeros_like(grad_image[:1])
        *saved, velocities, w2c = ctx.saved_tensors
        compute_w2c_grad = ctx.needs_input_grad[7]
        (
            grad_means, grad_scales, grad_rotations, grad_opacities,
            grad_sh_coefficients_0, grad_sh_coefficients_rest, grad_w2c
        ) = _C.backward(
            ctx.densification_info,
            grad_image,
            grad_alpha,
            grad_depth,
            *saved,
            # w2c sits in its usual positional slot (first as_tuple() entry);
            # compute_w2c_grad is appended after buffer_state
            w2c,
            *ctx.rasterizer_settings._replace(velocities=velocities).as_tuple()[1:],
            *ctx.buffer_state,
            compute_w2c_grad,
        )
        return (
            grad_means,
            grad_scales,
            grad_rotations,
            grad_opacities,
            grad_sh_coefficients_0,
            grad_sh_coefficients_rest,
            None,  # densification_info
            grad_w2c if compute_w2c_grad else None,
            None,  # rasterizer_settings
        )


def diff_rasterize(
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    opacities: torch.Tensor,
    sh_coefficients_0: torch.Tensor,
    sh_coefficients_rest: torch.Tensor,
    densification_info: torch.Tensor,
    rasterizer_settings: RasterizerSettings,
    w2c: Optional[torch.Tensor] = None,
) -> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]':
    """Returns (image, alpha, accumulated depth, surface depth) — each (.,H,W).

    The depth map is alpha-weighted accumulated depth; divide by alpha
    (clamped) to obtain the expected depth — a MEAN along the ray, pulled far by
    anything behind the first surface.

    The surface depth is the z at which accumulated transmittance first drops
    below 0.5, i.e. the first opaque surface. It is FORWARD ONLY (no gradient).
    On grazing geometry the two diverge badly: one flat Gaussian spanning
    5--40 m of road reports its centre as the mean, measured x8.25 too far at
    5 m on scene-0796 (2026-09-17).

    Pass `w2c` to make the view matrix a differentiable input (camera pose
    gradients); it takes precedence over `rasterizer_settings.w2c`. The
    returned gradient covers the geometric path only (mean projection incl.
    the Jacobian-through-depth term) — covariance-through-W and SH
    view-direction contributions are omitted.
    """
    if w2c is None:
        w2c = rasterizer_settings.w2c
    return _Rasterize.apply(
        means,
        scales,
        rotations,
        opacities,
        sh_coefficients_0,
        sh_coefficients_rest,
        densification_info,
        w2c.contiguous(),
        rasterizer_settings,
    )


def rasterize(
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    opacities: torch.Tensor,
    sh_coefficients_0: torch.Tensor,
    sh_coefficients_rest: torch.Tensor,
    rasterizer_settings: RasterizerSettings,
    to_chw: bool,
    clamp_output: bool = True,
) -> torch.Tensor:
    return _C.inference(
        means,
        scales,
        rotations,
        opacities,
        sh_coefficients_0,
        sh_coefficients_rest,
        *rasterizer_settings.as_tuple(),
        to_chw,
        clamp_output,
    )


def update_pruning_scores(
    scores: torch.Tensor,
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    opacities: torch.Tensor,
    sh_coefficients_0: torch.Tensor,
    sh_coefficients_rest: torch.Tensor,
    rasterizer_settings: RasterizerSettings,
) -> torch.Tensor:
    return _C.pruning_scores(
        scores,
        means,
        scales,
        rotations,
        opacities,
        sh_coefficients_0,
        sh_coefficients_rest,
        *rasterizer_settings.as_tuple(),
    )
