// gaussian_splatting_transport._codec: gaussian_splatting_codec for Python.
//
// It works on the arrays of rclpy messages as rclpy holds them,
// array.array('f') for GaussianSplats' float32[] fields and array.array('B')
// for CompressedGaussianSplats' data, so that a message is copied once each
// way and never element by element. Any C-contiguous float32 buffer (a numpy
// array, say) is taken as input too. The GIL is released while encoding and
// decoding.

#include <pybind11/pybind11.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gaussian_splatting_codec/codec.hpp"

namespace py = pybind11;
namespace codec = gaussian_splatting_codec;

namespace
{

// A float32 buffer's data and length, checked.
struct FloatArray
{
  const float * data = nullptr;
  std::size_t size = 0;
};

FloatArray floats(const py::buffer & b, const char * name)
{
  const py::buffer_info info = b.request();
  if (info.itemsize != 4 || (info.format != "f" && info.format != "<f" && info.format != "=f")) {
    throw py::type_error(std::string(name) + " is not a float32 array");
  }
  // C-contiguous, whatever the shape.
  py::ssize_t stride = info.itemsize;
  for (py::ssize_t d = info.ndim - 1; d >= 0; --d) {
    if (info.shape[d] > 1 && info.strides[d] != stride) {
      throw py::value_error(std::string(name) + " is not contiguous");
    }
    stride *= info.shape[d];
  }
  return {static_cast<const float *>(info.ptr), static_cast<std::size_t>(info.size)};
}

// An array.array of the given type code holding a copy of the bytes.
py::object makeArray(const char * typecode, const void * data, std::size_t bytes)
{
  py::object out = py::module_::import("array").attr("array")(typecode);
  if (bytes > 0) {
    out.attr("frombytes")(
      py::memoryview::from_memory(data, static_cast<py::ssize_t>(bytes)));
  }
  return out;
}

void checkSize(const char * field, std::size_t size, std::size_t expected)
{
  if (size != expected) {
    throw py::value_error(
            std::string(field) + " has " + std::to_string(size) + " values where " +
            std::to_string(expected) + " are expected");
  }
}

codec::PrimitiveType primitiveType(int type)
{
  if (type != 0 && type != 1) {
    throw py::value_error("unknown type " + std::to_string(type));
  }
  return static_cast<codec::PrimitiveType>(type);
}

// The view of a GaussianSplats message's arrays, with the count the means
// imply and every other array checked against it.
codec::SplatView view(
  int type, int sh_degree, const py::buffer & means, const py::buffer & scales,
  const py::buffer & quats, const py::buffer & opacities, const py::buffer & sh_dc,
  const py::buffer & sh_rest)
{
  if (sh_degree < 0 || sh_degree > 255) {
    throw py::value_error("sh_degree outside 0 to 255");
  }
  codec::SplatView v;
  v.type = primitiveType(type);
  v.sh_degree = static_cast<std::uint8_t>(sh_degree);
  const FloatArray m = floats(means, "means");
  if (m.size % 3 != 0) {
    throw py::value_error("means has " + std::to_string(m.size) + " values");
  }
  v.count = m.size / 3;
  const FloatArray s = floats(scales, "scales");
  const FloatArray q = floats(quats, "quats");
  const FloatArray o = floats(opacities, "opacities");
  const FloatArray dc = floats(sh_dc, "sh_dc");
  const FloatArray rest = floats(sh_rest, "sh_rest");
  checkSize("scales", s.size, codec::scaleComponents(v.type) * v.count);
  checkSize("quats", q.size, 4 * v.count);
  checkSize("opacities", o.size, v.count);
  checkSize("sh_dc", dc.size, 3 * v.count);
  checkSize("sh_rest", rest.size, codec::restComponents(v.sh_degree) * v.count);
  v.means = m.data;
  v.scales = s.data;
  v.quats = q.data;
  v.opacities = o.data;
  v.sh_dc = dc.data;
  v.sh_rest = rest.data;
  return v;
}

py::object encodeIntStep(
  int type, int sh_degree, const py::buffer & means, const py::buffer & scales,
  const py::buffer & quats, const py::buffer & opacities, const py::buffer & sh_dc,
  const py::buffer & sh_rest, int position_bits, int rotation_bits, double dc_step,
  double sh_step, int zstd_level)
{
  const codec::SplatView v = view(type, sh_degree, means, scales, quats, opacities, sh_dc, sh_rest);
  if (position_bits < 0 || position_bits > 255 || rotation_bits < 0 || rotation_bits > 255) {
    throw codec::CodecError("position_bits or rotation_bits out of range");
  }
  codec::IntStepOptions options;
  options.position_bits = static_cast<std::uint8_t>(position_bits);
  options.rotation_bits = static_cast<std::uint8_t>(rotation_bits);
  options.dc_step = static_cast<float>(dc_step);
  options.sh_step = static_cast<float>(sh_step);
  options.zstd_level = zstd_level;
  std::vector<std::uint8_t> payload;
  {
    py::gil_scoped_release release;
    payload = codec::encodeIntStep(v, options);
  }
  return makeArray("B", payload.data(), payload.size());
}

py::object encodeFloat32Shuffle(
  int type, int sh_degree, const py::buffer & means, const py::buffer & scales,
  const py::buffer & quats, const py::buffer & opacities, const py::buffer & sh_dc,
  const py::buffer & sh_rest, int zstd_level)
{
  const codec::SplatView v = view(type, sh_degree, means, scales, quats, opacities, sh_dc, sh_rest);
  codec::Float32ShuffleOptions options;
  options.zstd_level = zstd_level;
  std::vector<std::uint8_t> payload;
  {
    py::gil_scoped_release release;
    payload = codec::encodeFloat32Shuffle(v, options);
  }
  return makeArray("B", payload.data(), payload.size());
}

py::tuple decode(
  const std::string & format, int type, int sh_degree, std::uint64_t count,
  const py::buffer & data)
{
  if (sh_degree < 0 || sh_degree > 255) {
    throw py::value_error("sh_degree outside 0 to 255");
  }
  const codec::PrimitiveType t = primitiveType(type);
  const py::buffer_info info = data.request();
  if (info.itemsize != 1 || (info.ndim > 1)) {
    throw py::type_error("data is not a byte array");
  }
  codec::Splats s;
  {
    py::gil_scoped_release release;
    s = codec::decode(
      format, t, static_cast<std::uint8_t>(sh_degree), static_cast<std::size_t>(count),
      static_cast<const std::uint8_t *>(info.ptr), static_cast<std::size_t>(info.size));
  }
  const auto array = [](const std::vector<float> & v) {
      return makeArray("f", v.data(), v.size() * sizeof(float));
    };
  return py::make_tuple(
    array(s.means), array(s.scales), array(s.quats), array(s.opacities), array(s.sh_dc),
    array(s.sh_rest));
}

}  // namespace

PYBIND11_MODULE(_codec, m)
{
  m.doc() = "gaussian_splatting_codec: the payload formats of CompressedGaussianSplats";

  py::register_exception<codec::CodecError>(m, "CodecError", PyExc_ValueError);

  m.attr("INT_STEP_ZSTD") = codec::kIntStepZstd;
  m.attr("FLOAT32_SHUFFLE_ZSTD") = codec::kFloat32ShuffleZstd;
  const codec::IntStepOptions int_step;
  const codec::Float32ShuffleOptions shuffle;

  m.def("is_known_format", &codec::isKnownFormat, py::arg("format"));

  m.def(
    "encode_int_step", &encodeIntStep,
    "Encodes a GaussianSplats message's arrays as int-step-zstd; returns array.array('B').",
    py::arg("type"), py::arg("sh_degree"), py::arg("means"), py::arg("scales"), py::arg("quats"),
    py::arg("opacities"), py::arg("sh_dc"), py::arg("sh_rest"),
    py::arg("position_bits") = static_cast<int>(int_step.position_bits),
    py::arg("rotation_bits") = static_cast<int>(int_step.rotation_bits),
    py::arg("dc_step") = static_cast<double>(int_step.dc_step),
    py::arg("sh_step") = static_cast<double>(int_step.sh_step),
    py::arg("zstd_level") = int_step.zstd_level);

  m.def(
    "encode_float32_shuffle", &encodeFloat32Shuffle,
    "Encodes a GaussianSplats message's arrays as float32-shuffle-zstd; returns "
    "array.array('B').",
    py::arg("type"), py::arg("sh_degree"), py::arg("means"), py::arg("scales"), py::arg("quats"),
    py::arg("opacities"), py::arg("sh_dc"), py::arg("sh_rest"),
    py::arg("zstd_level") = shuffle.zstd_level);

  m.def(
    "decode", &decode,
    "Decodes a payload of either format into (means, scales, quats, opacities, sh_dc, "
    "sh_rest), each array.array('f').",
    py::arg("format"), py::arg("type"), py::arg("sh_degree"), py::arg("count"), py::arg("data"));
}
