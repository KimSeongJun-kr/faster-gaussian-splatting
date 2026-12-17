#include <torch/extension.h>
#include "rasterization_api.h"
#include "lens_shutter.h"
#include "adam.h"
#include "filter3d.h"
#include "densification_api.h"

namespace rasterization_api = faster_gs::rasterization;
namespace adam_api = faster_gs::adam;
namespace filter3d_api = faster_gs::filter3d;
namespace densification_api = faster_gs::densification;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("LENS_SHUTTER_VERSION") = py::int_(rasterization_api::lens_shutter_version);
    m.def("forward", &rasterization_api::forward_wrapper);
    m.def("backward", &rasterization_api::backward_wrapper);
    m.def("inference", &rasterization_api::inference_wrapper);
    m.def("pruning_scores", &rasterization_api::pruning_scores_wrapper);
    m.def("adam_step", &adam_api::adam_step_wrapper);
    m.def("update_3d_filter", &filter3d_api::update_3d_filter_wrapper);
    m.def("relocation_adjustment", &densification_api::relocation_wrapper);
    m.def("add_noise", &densification_api::add_noise_wrapper,
          py::arg("raw_scales"), py::arg("raw_rotations"), py::arg("raw_opacities"),
          py::arg("means"), py::arg("current_lr"),
          py::arg("noise_scale") = py::none(), py::arg("random_samples") = py::none());
}
