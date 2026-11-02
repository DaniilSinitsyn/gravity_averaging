// Minimal bindings over the UNMODIFIED research sources (threads pinned only),
// so the port can be compared against them bit-for-bit on identical inputs.
#include "gravity_sampson.h"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace colmap;
PYBIND11_MODULE(refsampson, m) {
  py::class_<GravitySampsonOptions>(m, "GravitySampsonOptions")
      .def(py::init<>())
      .def_readwrite("pipeline", &GravitySampsonOptions::pipeline)
      .def_readwrite("shared_calib", &GravitySampsonOptions::shared_calib)
      .def_readwrite("random_seed", &GravitySampsonOptions::random_seed)
      .def_readwrite("use_hartley_init", &GravitySampsonOptions::use_hartley_init)
      .def_readwrite("prior_weight", &GravitySampsonOptions::prior_weight);
  m.def("run_gravity_calib_sampson", &RunGravityCalibSampsonPipeline);
}
