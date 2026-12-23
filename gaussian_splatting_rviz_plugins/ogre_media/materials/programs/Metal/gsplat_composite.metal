// Composites the half-resolution splat target over the full-resolution scene.

struct CompositeIn
{
    float3 position [[attribute(0)]];
    float2 uv       [[attribute(8)]];
};

struct CompositeOut
{
    float4 position [[position]];
    float2 uv;
};

vertex CompositeOut gsplat_composite_vp(CompositeIn in [[stage_in]])
{
    CompositeOut out;
    // Rectangle2D vertices arrive in clip space already.
    out.position = float4(in.position.xy, 0.0, 1.0);
    out.uv = in.uv;
    return out;
}

// See color_conversion.hpp, whose convertColor() convertColor() here is.
struct CompositeUniforms
{
    float4 to_bt709_r;
    float4 to_bt709_g;
    float4 to_bt709_b;
    float4 luminance;
    float convert;
    float encoding;
    float nits_scale;
    float exposure;
    float ceiling;
    float shoulder;
    float extended;
};

static float3 decodeColor(float3 v, constant CompositeUniforms & u)
{
    if (u.encoding < 0.5) {
        v = metal::max(v, 0.0);
        return metal::select(
            metal::pow((v + 0.055) / 1.055, 2.4), v / 12.92, v <= 0.04045);
    }
    if (u.encoding > 2.5) {
        v = metal::saturate(v);
        const float3 scene = metal::select(
            (metal::exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12.0,
            v * v / 3.0, v <= 0.5);
        const float y = metal::dot(u.luminance.xyz, scene);
        return scene * (1000.0 * metal::pow(metal::max(y, 1e-6), 0.2) * u.nits_scale);
    }
    if (u.encoding > 1.5) {
        const float3 p = metal::pow(metal::saturate(v), 1.0 / 78.84375);
        const float3 l = metal::max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p);
        return metal::pow(l, 1.0 / 0.1593017578125) * (10000.0 * u.nits_scale);
    }
    return v;
}

// `s` is premultiplied, and so is what is returned, which is blended with
// "one one_minus_src_alpha".
static half4 convertColor(float4 s, constant CompositeUniforms & u)
{
    const float alpha = metal::saturate(s.a);
    if (u.convert < 0.5) {
        return half4(half3(metal::saturate(s.rgb)), half(alpha));
    }
    if (alpha < 1e-4) {
        return half4(0.0h, 0.0h, 0.0h, half(alpha));
    }
    const float3 v = decodeColor(s.rgb / alpha, u);
    float3 rgb = u.exposure * float3(
        metal::dot(u.to_bt709_r.xyz, v), metal::dot(u.to_bt709_g.xyz, v),
        metal::dot(u.to_bt709_b.xyz, v));
    const float peak = metal::max3(rgb.r, rgb.g, rgb.b);
    const float knee = 0.8 * u.ceiling;
    if (u.shoulder > 0.5 && peak > knee) {
        const float range = u.ceiling - knee;
        const float4 x = float4(rgb, peak);
        const float4 rolled = metal::select(
            x, knee + range * (1.0 - metal::exp((knee - x) / range)), x > knee);
        rgb = metal::mix(rolled.rgb, rgb * rolled.a / peak, 0.4);
    }
    rgb = metal::min(rgb, u.ceiling);
    if (u.extended < 0.5) {
        rgb = metal::max(rgb, 0.0);
    }
    const float3 x = metal::abs(rgb);
    const float3 y = metal::select(
        1.055 * metal::pow(x, 1.0 / 2.4) - 0.055, 12.92 * x, x <= 0.0031308);
    return half4(half3(metal::sign(rgb) * y * alpha), half(alpha));
}

fragment half4 gsplat_composite_fp(
    CompositeOut in [[stage_in]],
    constant CompositeUniforms & u [[buffer(CONST_SLOT_START)]],
    metal::texture2d<float> splat_texture [[texture(0)]],
    metal::sampler splat_sampler [[sampler(0)]])
{
    return convertColor(splat_texture.sample(splat_sampler, in.uv), u);
}

// With MetalFX upscaling: the colour MetalFX upscaled, and the alpha of the
// target it upscaled from, filtered, since MetalFX writes an alpha of one.
fragment half4 gsplat_composite_upscaled_fp(
    CompositeOut in [[stage_in]],
    constant CompositeUniforms & u [[buffer(CONST_SLOT_START)]],
    metal::texture2d<float> upscaled_texture [[texture(0)]],
    metal::texture2d<float> splat_texture [[texture(1)]],
    metal::sampler upscaled_sampler [[sampler(0)]],
    metal::sampler splat_sampler [[sampler(1)]])
{
    // Sharpening can undershoot below zero at an edge.
    const float3 colour =
        metal::max(upscaled_texture.sample(upscaled_sampler, in.uv).rgb, 0.0);
    return convertColor(
        float4(colour, splat_texture.sample(splat_sampler, in.uv).a), u);
}
