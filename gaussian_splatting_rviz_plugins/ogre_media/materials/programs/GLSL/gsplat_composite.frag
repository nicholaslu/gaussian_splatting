#version 120

uniform sampler2D splat_texture;

// See color_conversion.hpp, whose convertColor() this is.
uniform vec4 to_bt709_r;
uniform vec4 to_bt709_g;
uniform vec4 to_bt709_b;
uniform vec4 luminance;
uniform float convert;
uniform float encoding;
uniform float nits_scale;
uniform float exposure;
uniform float ceiling;
uniform float shoulder;
uniform float extended;

varying vec2 frag_uv;

vec3 select(vec3 below, vec3 above, vec3 value, float edge)
{
  // Zero where value <= edge.
  return mix(below, above, vec3(1.0) - step(value, vec3(edge)));
}

vec3 decode(vec3 v)
{
  if (encoding < 0.5) {
    v = max(v, 0.0);
    return select(v / 12.92, pow((v + 0.055) / 1.055, vec3(2.4)), v, 0.04045);
  }
  if (encoding > 2.5) {
    v = clamp(v, 0.0, 1.0);
    vec3 scene = select(
      v * v / 3.0, (exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12.0, v, 0.5);
    float y = dot(luminance.xyz, scene);
    return scene * (1000.0 * pow(max(y, 1e-6), 0.2) * nits_scale);
  }
  if (encoding > 1.5) {
    vec3 p = pow(clamp(v, 0.0, 1.0), vec3(1.0 / 78.84375));
    vec3 l = max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p);
    return pow(l, vec3(1.0 / 0.1593017578125)) * (10000.0 * nits_scale);
  }
  return v;
}

void main()
{
  // The target holds premultiplied alpha, and what is written here is blended
  // with "one one_minus_src_alpha".
  vec4 s = texture2D(splat_texture, frag_uv);
  float alpha = clamp(s.a, 0.0, 1.0);
  if (convert < 0.5) {
    gl_FragColor = vec4(clamp(s.rgb, 0.0, 1.0), alpha);
    return;
  }
  if (alpha < 1e-4) {
    gl_FragColor = vec4(0.0, 0.0, 0.0, alpha);
    return;
  }
  vec3 v = decode(s.rgb / alpha);
  vec3 rgb = exposure * vec3(
    dot(to_bt709_r.xyz, v), dot(to_bt709_g.xyz, v), dot(to_bt709_b.xyz, v));
  float peak = max(rgb.r, max(rgb.g, rgb.b));
  float knee = 0.8 * ceiling;
  if (shoulder > 0.5 && peak > knee) {
    float range = ceiling - knee;
    vec4 x = vec4(rgb, peak);
    vec4 rolled = mix(
      x, knee + range * (1.0 - exp((knee - x) / range)), vec4(greaterThan(x, vec4(knee))));
    rgb = mix(rolled.rgb, rgb * rolled.a / peak, 0.4);
  }
  rgb = min(rgb, vec3(ceiling));
  if (extended < 0.5) {
    rgb = max(rgb, 0.0);
  }
  vec3 x = abs(rgb);
  vec3 y = select(12.92 * x, 1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055, x, 0.0031308);
  gl_FragColor = vec4(sign(rgb) * y * alpha, alpha);
}
