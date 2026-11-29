#version 120

// surfelAlpha() in splat_view.hpp, evaluated at this fragment's pixel centre.

uniform float eps2d;       // the screen-space filter's variance in px^2
uniform float near_depth;  // the camera's near clip; very negative if orthographic

varying vec3 surfel_tu;
varying vec3 surfel_tv;
varying vec3 surfel_tw;
varying vec2 surfel_filter_centre;
varying vec2 surfel_pixel;
varying vec4 splat_colour;

void main()
{
  // The ray through the pixel meets the disc's plane at (u, v), in standard
  // deviations along the disc's axes.
  vec2 pixel = surfel_pixel;
  vec3 k = pixel.x * surfel_tw - surfel_tu;
  vec3 l = pixel.y * surfel_tw - surfel_tv;
  vec3 p = cross(k, l);
  if (p.z == 0.0) {
    discard;
  }
  vec2 uv = p.xy / p.z;
  float rho = dot(uv, uv);
  if (eps2d > 0.0) {
    vec2 d = surfel_filter_centre - pixel;
    rho = min(rho, dot(d, d) / eps2d);
  }
  float depth = dot(vec3(uv, 1.0), surfel_tw);
  if (depth < near_depth) {
    discard;
  }
  float alpha = min(0.99, splat_colour.a * exp(-0.5 * rho));
  if (alpha < 0.00392156862) {
    discard;
  }
  // Premultiplied alpha, paired with "scene_blend one one_minus_src_alpha".
  gl_FragColor = vec4(splat_colour.rgb * alpha, alpha);
}
