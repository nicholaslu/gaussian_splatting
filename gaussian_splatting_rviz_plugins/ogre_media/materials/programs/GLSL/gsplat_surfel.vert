#version 120

// One ProjectedSurfel per visible 2D disc (TYPE_2DGS), prepared by the GL 4.3
// compute backend; see projectSurfel() in splat_view.hpp. Pixel coordinates
// follow the 2DGS reference: centres on integers, rows counted upwards.
attribute vec4 uv0;     // T_u, T_v.x
attribute vec4 uv1;     // T_v.yz, T_w.xy
attribute vec4 uv2;     // T_w.z, filter centre, box min x
attribute vec4 uv3;     // box min y, box max, normalised device depth
attribute vec4 colour;  // RGB and opacity
attribute vec2 uv4;     // quad corner in [-1, 1]

uniform vec4 viewport_size;
// -1 while drawing into a render texture Ogre flips, as OpenGL render textures
// are. Preparation projects without the flip, so the whole quad is mirrored.
uniform float render_target_flipping;

varying vec3 surfel_tu;
varying vec3 surfel_tv;
varying vec3 surfel_tw;
varying vec2 surfel_filter_centre;
varying vec2 surfel_pixel;
varying vec4 splat_colour;

void main()
{
  // The box holds the pixel centres to draw. Its edges move out half a pixel
  // so that the quad covers whole pixels, and are held to the viewport so a
  // box reaching far off screen does not cost interpolation precision.
  vec2 box_min = vec2(uv2.w, uv3.x) - 0.5;
  vec2 box_max = uv3.yz + 0.5;
  vec2 low = vec2(-0.5);
  vec2 high = viewport_size.xy - 0.5;
  box_min = clamp(box_min, low, high);
  box_max = clamp(box_max, low, high);
  vec2 pixel = mix(box_min, box_max, uv4 * 0.5 + 0.5);

  gl_Position = vec4((pixel + 0.5) * 2.0 * viewport_size.zw - 1.0, uv3.w, 1.0);
  gl_Position.y *= render_target_flipping;

  surfel_tu = uv0.xyz;
  surfel_tv = vec3(uv0.w, uv1.xy);
  surfel_tw = vec3(uv1.zw, uv2.x);
  surfel_filter_centre = uv2.yz;
  surfel_pixel = pixel;
  splat_colour = colour;
}
