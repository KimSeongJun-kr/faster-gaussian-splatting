from functools import lru_cache
from math import isfinite, sqrt
from typing import Any, NamedTuple, Optional, Sequence, Tuple

import torch
from torch.autograd.function import once_differentiable

from FasterGSCudaBackend import _C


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


def undistort_point(distortion: Sequence[float], x: float, y: float) -> Tuple[float, float]:
    """Inverse of `distort_point` by fixed-point iteration. Raises ValueError where it does not converge."""
    u, v = x, y
    for _ in range(200):
        x_d, y_d = distort_point(distortion, u, v)
        if not (isfinite(x_d) and isfinite(y_d)) or abs(u) + abs(v) > 100:
            break
        error_x, error_y = x - x_d, y - y_d
        if abs(error_x) + abs(error_y) < 1e-10:
            return u, v
        u, v = u + error_x, v + error_y
    raise ValueError(f'distortion {tuple(distortion)} cannot be inverted at normalized image point ({x:.3f}, {y:.3f})')


@lru_cache(maxsize=256)
def _lens_bounds(
    distortion: Tuple[float, ...], width: int, height: int,
    focal_x: float, focal_y: float, center_x: float, center_y: float,
) -> Tuple[float, float, float, float, float]:
    """(max_radius_sq, clip_left, clip_right, clip_top, clip_bottom) from the undistorted image border."""
    n = 16
    border = [(i / n * width, y) for i in range(n + 1) for y in (0, height)]
    border += [(x, i / n * height) for i in range(n + 1) for x in (0, width)]
    points = [undistort_point(distortion, (u - center_x) / focal_x, (v - center_y) / focal_y) for u, v in border]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    margin_x, margin_y = _CLIP_MARGIN * (max(xs) - min(xs)), _CLIP_MARGIN * (max(ys) - min(ys))
    border_radius = sqrt(max(x * x + y * y for x, y in points))

    # largest radius up to which the radial part grows, at most a little beyond the image
    def radial(r: float) -> float:
        return distort_point(distortion[:2] + (0.0, 0.0) + distortion[4:], r, 0.0)[0]

    max_radius, n_steps = 0.0, 400
    for i in range(1, n_steps + 1):
        r = 1.3 * border_radius * i / n_steps
        if radial(r) - radial(r - 1.3 * border_radius / n_steps) <= 0.1 * 1.3 * border_radius / n_steps:
            break
        max_radius = r
    if max_radius < border_radius:
        raise ValueError(f'distortion {distortion} folds back inside the image (use a fisheye model instead)')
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
) -> torch.Tensor:
    """`RasterizerSettings.lens_shutter` for one image.

    distortion: OpenCV coefficients (k1, k2, p1, p2[, k3[, k4, k5, k6]]).
    readout_time: seconds from the first to the last column (row if `vertical`), negative if read in the
        other direction. The view matrix holds at the middle of the readout.
    velocity, angular_velocity: motion of the camera in its own frame at that time, per second.
    projection: how the 2d covariance is obtained, both have exact projected positions.
        'jacobian': linearization of the full projection at the mean (one projection per primitive).
        'unscented': 7 projected sigma points as in 3DGUT, which also moves the 2d mean.
        Primitives with a sigma point close to the camera plane or with a mean more than 15% outside of the
        image fall back to 'jacobian', whose clipping keeps them from covering the image.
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
        *distortion, *bounds, float(vertical), float(readout_time),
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
    # world space velocity of every primitive (N, 3), None = all static. Moves them over the readout of
    # `lens_shutter`, without effect for a global shutter. Not differentiable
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
        ctx.rasterizer_settings = rasterizer_settings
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
        *saved, w2c = ctx.saved_tensors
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
            *ctx.rasterizer_settings.as_tuple()[1:],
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
