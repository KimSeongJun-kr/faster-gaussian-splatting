#pragma once

#include "lens_shutter.h"
#include "buffer_utils.h"
#include "helper_math.h"

namespace faster_gs::rasterization::kernels {

    // Everything the projection of one primitive needs beyond the pinhole code. The rows of the
    // view matrix are those at the primitive's own exposure time, so the pinhole code that follows
    // works on them unchanged; `a` then maps pinhole pixels to distorted, sheared pixels (2x2).
    struct LensProjection {
        float4 w2c_r1, w2c_r2, w2c_r3;
        float2 mean2d;
        float a11, a12, a21, a22; // shear * distortion, the exact jacobian of the 2d mean if in_view
        float shear11, shear12, shear21, shear22;
        float n; // readout position at which the primitive is exposed
        float depth; // camera space z at that time
        bool in_view; // within the clipping bounds of the ewa jacobian
        // backward only
        float3 du_dp_ref, dv_dp_ref; // jacobian of the 2d mean w.r.t. the mean in the reference camera frame
        float3 e_r1, e_r2, e_r3; // rotation from the reference camera frame to the one at exposure time
        float3 p_dot; // derivative of the camera space mean w.r.t. the readout position
        float3 dn_dp; // derivative of the readout position w.r.t. the camera space mean
    };

    __device__ inline float lens_dot_hom(const float4& row, const float3& v) {
        return row.x * v.x + row.y * v.y + row.z * v.z + row.w;
    }

    // Over the readout, a primitive with the world space velocity u moves relative to the camera like a static
    // one in front of a camera with the velocity v - W * u. `velocities` is nullptr if all primitives are static.
    __device__ inline LensShutter relative_to_primitive(
        LensShutter lens, const float4* w2c, const float3* velocities, const uint primitive_idx)
    {
        if (velocities == nullptr) return lens;
        const float3 u = velocities[primitive_idx];
        lens.vx -= w2c[0].x * u.x + w2c[0].y * u.y + w2c[0].z * u.z;
        lens.vy -= w2c[1].x * u.x + w2c[1].y * u.y + w2c[1].z * u.z;
        lens.vz -= w2c[2].x * u.x + w2c[2].y * u.y + w2c[2].z * u.z;
        return lens;
    }

    // Second derivatives of the distortion. Its jacobian is symmetric, so 4 numbers cover both components:
    // (d x_d / dx dx, d x_d / dx dy = d y_d / dx dx, d x_d / dy dy = d y_d / dx dy, d y_d / dy dy).
    // Beyond the radius limit, outside the image, the change of the jacobian is neglected.
    __device__ inline float4 distort_second_derivatives(const LensShutter& lens, const float x, const float y) {
        const float r_sq = x * x + y * y;
        if (r_sq > lens.max_radius_sq) return make_float4(0.0f);
        const float numerator = 1.0f + r_sq * (lens.k1 + r_sq * (lens.k2 + r_sq * lens.k3));
        const float denominator = 1.0f + r_sq * (lens.k4 + r_sq * (lens.k5 + r_sq * lens.k6));
        const float d_numerator = lens.k1 + r_sq * (2.0f * lens.k2 + r_sq * 3.0f * lens.k3);
        const float d_denominator = lens.k4 + r_sq * (2.0f * lens.k5 + r_sq * 3.0f * lens.k6);
        const float dd_numerator = 2.0f * lens.k2 + r_sq * 6.0f * lens.k3;
        const float dd_denominator = 2.0f * lens.k5 + r_sq * 6.0f * lens.k6;
        const float radial = numerator / denominator;
        const float d_radial = (d_numerator - radial * d_denominator) / denominator;
        const float dd_radial = (dd_numerator - 2.0f * d_radial * d_denominator - radial * dd_denominator) / denominator;
        return make_float4(
            6.0f * x * d_radial + 4.0f * x * x * x * dd_radial + 6.0f * lens.p2,
            2.0f * y * d_radial + 4.0f * x * x * y * dd_radial + 2.0f * lens.p1,
            2.0f * x * d_radial + 4.0f * x * y * y * dd_radial + 2.0f * lens.p2,
            6.0f * y * d_radial + 4.0f * y * y * y * dd_radial + 6.0f * lens.p1
        );
    }

    // distorted normalized coordinates and their jacobian
    __device__ inline float2 distort(
        const LensShutter& lens,
        const float x,
        const float y,
        float& d11,
        float& d12,
        float& d21,
        float& d22)
    {
        const float r_sq_raw = x * x + y * y;
        const bool outside = r_sq_raw > lens.max_radius_sq;
        const float shrink = outside ? sqrtf(lens.max_radius_sq / r_sq_raw) : 1.0f;
        const float a = x * shrink;
        const float b = y * shrink;
        const float r_sq = a * a + b * b;
        const float numerator = 1.0f + r_sq * (lens.k1 + r_sq * (lens.k2 + r_sq * lens.k3));
        const float denominator = 1.0f + r_sq * (lens.k4 + r_sq * (lens.k5 + r_sq * lens.k6));
        const float d_numerator = lens.k1 + r_sq * (2.0f * lens.k2 + r_sq * 3.0f * lens.k3);
        const float d_denominator = lens.k4 + r_sq * (2.0f * lens.k5 + r_sq * 3.0f * lens.k6);
        const float radial = numerator / denominator;
        const float two_d_radial = 2.0f * (d_numerator - radial * d_denominator) / denominator;
        const float2 distorted = make_float2(
            a * radial + 2.0f * lens.p1 * a * b + lens.p2 * (r_sq + 2.0f * a * a),
            b * radial + lens.p1 * (r_sq + 2.0f * b * b) + 2.0f * lens.p2 * a * b
        );
        d11 = radial + a * a * two_d_radial + 2.0f * lens.p1 * b + 6.0f * lens.p2 * a;
        d12 = a * b * two_d_radial + 2.0f * lens.p1 * a + 2.0f * lens.p2 * b;
        d21 = d12;
        d22 = radial + b * b * two_d_radial + 6.0f * lens.p1 * b + 2.0f * lens.p2 * a;
        if (!outside) return distorted;

        // f(q) = |q| / R * D(R q / |q|): D's jacobian across the radius, D / R along it
        const float radius_rcp = 1.0f / sqrtf(r_sq);
        const float ux = a * radius_rcp;
        const float uy = b * radius_rcp;
        const float radial_x = distorted.x * radius_rcp - (d11 * ux + d12 * uy);
        const float radial_y = distorted.y * radius_rcp - (d21 * ux + d22 * uy);
        d11 += radial_x * ux;
        d12 += radial_x * uy;
        d21 += radial_y * ux;
        d22 += radial_y * uy;
        return distorted / shrink;
    }

    // n_start is the initial guess of the readout position
    template <int n_newton_steps = 6>
    __device__ inline LensProjection project_with_lens_shutter(
        const LensShutter& lens,
        const float4* w2c,
        const float3& mean3d,
        const float width,
        const float height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y,
        const float n_start = 0.0f)
    {
        // lower bounds of 1 - (image velocity / readout velocity): for the drawn size and the gradient, and for
        // newton's method, which would stop short of the solution with the first one
        constexpr float min_slope = 0.25f;
        constexpr float min_solver_slope = 0.02f;
        constexpr float max_exposure_error = 0.01f; // of the readout position

        const float4 r1 = w2c[0], r2 = w2c[1], r3 = w2c[2];
        const float3 p_ref = make_float3(lens_dot_hom(r1, mean3d), lens_dot_hom(r2, mean3d), lens_dot_hom(r3, mean3d));
        const float3 v = make_float3(lens.vx, lens.vy, lens.vz);
        const float3 w = make_float3(lens.wx, lens.wy, lens.wz);
        const float w_sq = dot(w, w);
        const bool vertical = lens.vertical != 0.0f;
        const float n_lines_rcp = 1.0f / (vertical ? height : width);
        const bool rolling = lens.readout_time != 0.0f;

        LensProjection out;
        float n = n_start;
        // newton's method on n = line(n) / n_lines - 0.5; the last pass only evaluates
        const int n_passes = rolling ? n_newton_steps + 1 : 1;
        for (int i = 0; i < n_passes; i++) {
            // E = exp(-[w] t), the sines are expanded as |w| t stays far below 0.1
            const float t = n * lens.readout_time + lens.mid_time;
            const float angle_sq = w_sq * t * t;
            const float s = -t * (1.0f - angle_sq / 6.0f);
            const float c = t * t * (0.5f - angle_sq / 24.0f);
            out.e_r1 = make_float3(1.0f - c * (w.y * w.y + w.z * w.z), c * w.x * w.y - s * w.z, c * w.x * w.z + s * w.y);
            out.e_r2 = make_float3(c * w.x * w.y + s * w.z, 1.0f - c * (w.x * w.x + w.z * w.z), c * w.y * w.z - s * w.x);
            out.e_r3 = make_float3(c * w.x * w.z - s * w.y, c * w.y * w.z + s * w.x, 1.0f - c * (w.x * w.x + w.y * w.y));
            const float3 q = p_ref - t * v;
            const float3 p = make_float3(dot(out.e_r1, q), dot(out.e_r2, q), dot(out.e_r3, q));

            const float z_rcp = 1.0f / fmaxf(p.z, lens.near_plane); // culled later if behind
            const float x = p.x * z_rcp;
            const float y = p.y * z_rcp;
            float d11, d12, d21, d22;
            const float2 distorted = distort(lens, x, y, d11, d12, d21, d22);
            out.mean2d = make_float2(distorted.x * focal_x + center_x, distorted.y * focal_y + center_y);

            // jacobian of the pixel position w.r.t. p
            const float3 du_dp = focal_x * z_rcp * make_float3(d11, d12, -(d11 * x + d12 * y));
            const float3 dv_dp = focal_y * z_rcp * make_float3(d21, d22, -(d21 * x + d22 * y));

            const float3 v_rotated = make_float3(dot(out.e_r1, v), dot(out.e_r2, v), dot(out.e_r3, v));
            out.p_dot = -lens.readout_time * (cross(w, p) + v_rotated);
            if (p.z < lens.near_plane) out.p_dot.z = 0.0f; // the depth is clamped there
            // image velocity in lines per unit readout position
            const float gx = dot(du_dp, out.p_dot) * n_lines_rcp;
            const float gy = dot(dv_dp, out.p_dot) * n_lines_rcp;
            const float slope = 1.0f - (vertical ? gy : gx);
            const float residual = n - ((vertical ? out.mean2d.y : out.mean2d.x) * n_lines_rcp - 0.5f);

            if (i + 1 < n_passes) {
                n = clamp(n - residual * (1.0f / fmaxf(slope, min_solver_slope)), -lens.max_readout_position, lens.max_readout_position);
                continue;
            }
            const float slope_rcp = 1.0f / fmaxf(slope, min_slope);

            // Like the ewa jacobian, the shear of the covariance is that of the closest direction within the clipping
            // bounds. The exact one grows with the distance from the image over the depth: primitives far above or
            // below the view, next to the camera plane, would be smeared over the whole image.
            out.in_view = x >= lens.clip_left && x <= lens.clip_right && y >= lens.clip_top && y <= lens.clip_bottom;
            float gx_shear = gx, gy_shear = gy;
            if (rolling && !out.in_view) {
                const float x_clipped = clamp(x, lens.clip_left, lens.clip_right);
                const float y_clipped = clamp(y, lens.clip_top, lens.clip_bottom);
                const float3 p_clipped = make_float3(x_clipped, y_clipped, 1.0f) * fmaxf(p.z, lens.near_plane);
                const float3 p_dot = -lens.readout_time * (cross(w, p_clipped) + v_rotated);
                const float x_dot = z_rcp * (p_dot.x - x_clipped * p_dot.z);
                const float y_dot = z_rcp * (p_dot.y - y_clipped * p_dot.z);
                gx_shear = focal_x * (d11 * x_dot + d12 * y_dot) * n_lines_rcp;
                gy_shear = focal_y * (d21 * x_dot + d22 * y_dot) * n_lines_rcp;
            }
            const float shear_rcp = 1.0f / fmaxf(1.0f - (vertical ? gy_shear : gx_shear), min_slope);

            // distortion in pixels
            const float s11 = d11, s12 = d12 * focal_x / focal_y;
            const float s21 = d21 * focal_y / focal_x, s22 = d22;
            // a clamped readout position does not move with the primitive
            const bool sheared = rolling && fabsf(n) < lens.max_readout_position;
            out.shear11 = 1.0f; out.shear12 = 0.0f;
            out.shear21 = 0.0f; out.shear22 = 1.0f;
            if (!sheared) {
                out.a11 = s11; out.a12 = s12;
                out.a21 = s21; out.a22 = s22;
                out.dn_dp = make_float3(0.0f);
                out.du_dp_ref = du_dp;
                out.dv_dp_ref = dv_dp;
            }
            else if (!vertical) {
                out.shear11 = shear_rcp; out.shear21 = gy_shear * shear_rcp;
                out.a11 = shear_rcp * s11; out.a12 = shear_rcp * s12;
                out.a21 = s21 + gy_shear * out.a11; out.a22 = s22 + gy_shear * out.a12;
                out.dn_dp = slope_rcp * n_lines_rcp * du_dp;
                out.du_dp_ref = slope_rcp * du_dp;
                out.dv_dp_ref = dv_dp + gy * out.du_dp_ref;
            }
            else {
                out.shear22 = shear_rcp; out.shear12 = gx_shear * shear_rcp;
                out.a21 = shear_rcp * s21; out.a22 = shear_rcp * s22;
                out.a11 = s11 + gx_shear * out.a21; out.a12 = s12 + gx_shear * out.a22;
                out.dn_dp = slope_rcp * n_lines_rcp * dv_dp;
                out.dv_dp_ref = slope_rcp * dv_dp;
                out.du_dp_ref = du_dp + gx * out.dv_dp_ref;
            }
            out.du_dp_ref = out.du_dp_ref.x * out.e_r1 + out.du_dp_ref.y * out.e_r2 + out.du_dp_ref.z * out.e_r3;
            out.dv_dp_ref = out.dv_dp_ref.x * out.e_r1 + out.dv_dp_ref.y * out.e_r2 + out.dv_dp_ref.z * out.e_r3;
            out.n = n;
            out.depth = p.z;
            out.w2c_r1 = make_float4(
                out.e_r1.x * r1.x + out.e_r1.y * r2.x + out.e_r1.z * r3.x,
                out.e_r1.x * r1.y + out.e_r1.y * r2.y + out.e_r1.z * r3.y,
                out.e_r1.x * r1.z + out.e_r1.y * r2.z + out.e_r1.z * r3.z,
                dot(out.e_r1, make_float3(r1.w, r2.w, r3.w) - t * v)
            );
            out.w2c_r2 = make_float4(
                out.e_r2.x * r1.x + out.e_r2.y * r2.x + out.e_r2.z * r3.x,
                out.e_r2.x * r1.y + out.e_r2.y * r2.y + out.e_r2.z * r3.y,
                out.e_r2.x * r1.z + out.e_r2.y * r2.z + out.e_r2.z * r3.z,
                dot(out.e_r2, make_float3(r1.w, r2.w, r3.w) - t * v)
            );
            out.w2c_r3 = make_float4(
                out.e_r3.x * r1.x + out.e_r3.y * r2.x + out.e_r3.z * r3.x,
                out.e_r3.x * r1.y + out.e_r3.y * r2.y + out.e_r3.z * r3.y,
                out.e_r3.x * r1.z + out.e_r3.y * r2.z + out.e_r3.z * r3.z,
                dot(out.e_r3, make_float3(r1.w, r2.w, r3.w) - t * v)
            );

            // Nothing is exposed at n if the primitive is on another line at that time: it leaves the view before its
            // line is read, or it is too fast for newton's method. A clamped n is right if the primitive is further
            // outside. All kernels cull at depth 0.
            const bool further_outside = fabsf(n) >= lens.max_readout_position && residual * n < 0.0f;
            if (rolling && fabsf(residual) > max_exposure_error && !further_outside) {
                out.depth = 0.0f;
                out.w2c_r3 = make_float4(0.0f);
            }
        }
        return out;
    }

    // Unscented transform with the parameters of 3DGUT (alpha = 1, beta = 2, kappa = 0): sigma points at the
    // mean and at +-sqrt(3) standard deviations along the principal axes, each projected with its own
    // exposure time. The point at the mean has weight 0 in the 2d mean and 2 in the covariance, the others 1/6.
    struct UnscentedProjection {
        bool valid; // false: use the jacobian instead, see below
        float2 mean2d;
        float3 cov2d; // xx, xy, yy
        // backward only
        float2 center; // projected mean
        float2 points[6]; // +x, -x, +y, -y, +z, -z
        float3 du_dp_ref[6], dv_dp_ref[6];
    };

    // 3DGUT only assigns tiles with the projected sigma points, a too large covariance does no harm there.
    // Here the covariance is what gets blended, so the cases in which the projection is far from linear
    // over the extent of a primitive are left to the (clipped) jacobian, or single primitives cover the image:
    // means outside of the clipping bounds, sigma points close to the camera plane or never exposed, and
    // primitives that move over the image along with the readout at half its speed or faster.
    constexpr float max_unscented_shear = 2.0f;
    constexpr float min_sigma_point_relative_depth = 0.2f;
    constexpr float sigma_point_spread = 1.73205080757f;

    __device__ inline UnscentedProjection project_unscented(
        const LensShutter& lens,
        const LensProjection& center,
        const float4* w2c,
        const float3& mean3d,
        const mat3x3& R,
        const float3& raw_scale,
        const float width,
        const float height,
        const float focal_x,
        const float focal_y,
        const float center_x,
        const float center_y)
    {
        UnscentedProjection out;
        out.valid = center.in_view && fmaxf(center.shear11, center.shear22) < max_unscented_shear;
        out.center = center.mean2d;
        const float min_depth = fmaxf(lens.near_plane, min_sigma_point_relative_depth * center.depth);
        const float3 axes[3] = {
            sigma_point_spread * expf(raw_scale.x) * make_float3(R.m11, R.m21, R.m31),
            sigma_point_spread * expf(raw_scale.y) * make_float3(R.m12, R.m22, R.m32),
            sigma_point_spread * expf(raw_scale.z) * make_float3(R.m13, R.m23, R.m33)
        };
        float2 sum = make_float2(0.0f); // relative to the center for precision
        #pragma unroll
        for (int i = 0; i < 6; i++) {
            const float3 point = i % 2 == 0 ? mean3d + axes[i / 2] : mean3d - axes[i / 2];
            const LensProjection projection = project_with_lens_shutter<2>(
                lens, w2c, point, width, height, focal_x, focal_y, center_x, center_y, center.n);
            if (projection.depth < min_depth) out.valid = false;
            out.points[i] = projection.mean2d;
            out.du_dp_ref[i] = projection.du_dp_ref;
            out.dv_dp_ref[i] = projection.dv_dp_ref;
            sum += projection.mean2d - center.mean2d;
        }
        const float2 offset = sum / 6.0f;
        out.mean2d = center.mean2d + offset;
        out.cov2d = 2.0f * make_float3(offset.x * offset.x, offset.x * offset.y, offset.y * offset.y);
        #pragma unroll
        for (int i = 0; i < 6; i++) {
            const float2 d = out.points[i] - out.mean2d;
            out.cov2d += make_float3(d.x * d.x, d.x * d.y, d.y * d.y) / 6.0f;
        }
        return out;
    }

    struct UnscentedGradients {
        float3 mean_ref; // w.r.t. the mean in the reference camera frame
        float3 mean; // w.r.t. the mean in world space
        float3 raw_scale;
        mat3x3 R;
    };

    // exact derivative of project_unscented. dL_dcov2d is that of the symmetric matrix, i.e.
    // dL = x * d(xx) + 2 * y * d(xy) + z * d(yy); dL_dmean_ref_direct is the gradient of the mean
    // that does not go through the 2d mean and covariance (the depth).
    __device__ inline UnscentedGradients project_unscented_backward(
        const UnscentedProjection& projection,
        const LensProjection& center,
        const float4* w2c,
        const mat3x3& R,
        const float3& raw_scale,
        const float2& dL_dmean2d,
        const float3& dL_dcov2d,
        const float3& dL_dmean_ref_direct)
    {
        const auto times_dL_dcov2d = [&](const float2& d) {
            return make_float2(dL_dcov2d.x * d.x + dL_dcov2d.y * d.y, dL_dcov2d.y * d.x + dL_dcov2d.z * d.y);
        };
        const float2 dL_dcenter = 4.0f * times_dL_dcov2d(projection.center - projection.mean2d);
        const float2 dL_dmean2d_total = dL_dmean2d - dL_dcenter;

        UnscentedGradients out;
        out.mean_ref = dL_dmean_ref_direct + dL_dcenter.x * center.du_dp_ref + dL_dcenter.y * center.dv_dp_ref;
        const float4 r1 = w2c[0], r2 = w2c[1], r3 = w2c[2];
        const auto to_world = [&](const float3& g) {
            return make_float3(
                r1.x * g.x + r2.x * g.y + r3.x * g.z,
                r1.y * g.x + r2.y * g.y + r3.y * g.z,
                r1.z * g.x + r2.z * g.y + r3.z * g.z
            );
        };
        float3 dL_daxis[3]; // w.r.t. the columns of R times the standard deviations
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            float3 dL_dpoints[2];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                const int i = 2 * k + j;
                const float2 dL_dpoint2d = (dL_dmean2d_total + 2.0f * times_dL_dcov2d(projection.points[i] - projection.mean2d)) / 6.0f;
                dL_dpoints[j] = dL_dpoint2d.x * projection.du_dp_ref[i] + dL_dpoint2d.y * projection.dv_dp_ref[i];
            }
            out.mean_ref += dL_dpoints[0] + dL_dpoints[1];
            dL_daxis[k] = sigma_point_spread * to_world(dL_dpoints[0] - dL_dpoints[1]);
        }
        out.mean = to_world(out.mean_ref);
        const float3 scale = expf(raw_scale);
        const float3 g1 = scale.x * dL_daxis[0], g2 = scale.y * dL_daxis[1], g3 = scale.z * dL_daxis[2];
        out.R = { g1.x, g2.x, g3.x, g1.y, g2.y, g3.y, g1.z, g2.z, g3.z };
        out.raw_scale = make_float3(
            R.m11 * g1.x + R.m21 * g1.y + R.m31 * g1.z,
            R.m12 * g2.x + R.m22 * g2.y + R.m32 * g2.z,
            R.m13 * g3.x + R.m23 * g3.y + R.m33 * g3.z
        );
        return out;
    }

}
