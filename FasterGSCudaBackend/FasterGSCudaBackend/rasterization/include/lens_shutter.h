#pragma once

namespace faster_gs::rasterization {

    // How the 2d mean and covariance of a primitive are obtained.
    // pinhole: ewa splatting, global shutter, no distortion; identical to the code without lens support
    // jacobian: exactly projected mean, covariance through the jacobian of the full projection
    // unscented: mean and covariance of 7 exactly projected sigma points, as in 3DGUT
    enum class Projection { pinhole, jacobian, unscented };

    // Lens distortion (OpenCV rational model) and rolling shutter of one image.
    // Passed to the kernels by value. The float layout is the one written by
    // `make_lens_shutter` in torch_bindings/rasterization.py; keep them in sync.
    // Raise the version with every change of the layout or of the projection, so that
    // callers can refuse an outdated build. Builds without the number are from before 2026-12-18.
    constexpr int lens_shutter_version = 2;
    struct LensShutter {
        // distortion: radial (1 + k1 r^2 + k2 r^4 + k3 r^6) / (1 + k4 r^2 + k5 r^4 + k6 r^6), tangential p1, p2
        float k1, k2, p1, p2, k3, k4, k5, k6;
        // beyond this squared radius the distortion is continued proportionally instead of
        // evaluating the polynomial, which may fold back into the image
        float max_radius_sq;
        // clipping bounds of the ewa jacobian in normalized (undistorted) image coordinates
        float clip_left, clip_right, clip_top, clip_bottom;
        // rolling shutter: the line at readout position n in [-0.5, 0.5] is exposed at mid_time + n * readout_time
        // relative to the time of the view matrix; n runs along x (vertical = 0) or y (vertical = 1)
        float vertical;
        float readout_time; // signed, 0 = global shutter
        float mid_time;
        // camera motion in the camera frame of the view matrix
        float vx, vy, vz; // linear velocity
        float wx, wy, wz; // angular velocity
        // readout positions are clamped to [-max_readout_position, max_readout_position]
        float max_readout_position;
        float near_plane;
        float unscented; // 0 = Projection::jacobian, 1 = Projection::unscented

        Projection projection() const { return unscented != 0.0f ? Projection::unscented : Projection::jacobian; }
    };

    // picks the instantiation of a kernel template for an optional LensShutter
    #define SELECT_PROJECTION_KERNEL(kernel, lens_shutter) \
        ((lens_shutter) == nullptr ? kernel<Projection::pinhole> : \
         (lens_shutter)->projection() == Projection::unscented ? kernel<Projection::unscented> : kernel<Projection::jacobian>)

    constexpr int n_lens_shutter_floats = sizeof(LensShutter) / sizeof(float);

}
