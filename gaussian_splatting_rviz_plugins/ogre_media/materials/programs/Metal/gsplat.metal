// Metal counterpart of ../GLSL/gsplat.{vert,frag}. Ogre's Metal attribute
// mapping puts VES_POSITION at 0, VES_DIFFUSE at 3 and TEXCOORD n at 8 + n
// (see MetalProgram::getAttributeIndex).

struct GaussianSplatIn
{
    // The per-instance data: which splat this instance draws, and the colour
    // its spherical harmonics give for this view. Everything else is read from
    // splatData, so a depth sort moves 8 bytes per splat, not a whole record.
    float splatIndex [[attribute(8)]];
    float3 color     [[attribute(3)]];
    float2 corner    [[attribute(10)]];  // quad corner in [-1, 1]
};

// One splat as three consecutive RGBA32F texels of splatData. Colour is absent
// because it is view dependent and arrives per instance.
struct GaussianSplat
{
    float3 position;
    float opacity;
    float3 scale;   // linear sigma in metres
    float4 quat;    // unit quaternion, ROS order (x, y, z, w)
};

struct GaussianSplatOut
{
    float4 position  [[position]];
    float4 color;
    float2 localCoord;
};

// Ogre reflects this struct (MetalProgram::analyzeParameterBuffer) and binds
// each member by NAME at the offset the Metal compiler assigned, so the names
// here must match the param_named entries in
// ../../scriptsMetal/gaussiansplat.material. Declaration order does not have
// to match; a name that does not match is silently never written.
struct GaussianSplatUniforms
{
    metal::float4x4 projmatrix;
    metal::float4x4 viewmatrix;
    float4 vpsize;
    float fovy;
    float eps2d;
    float fitted_variance;
    // Dimensions of the splat data texture: width, height, and the
    // reciprocals the GLSL path needs. Only .xy is used here.
    float4 splat_data_size;
    // Extent of the rasterised quad, in standard deviations. Fill rate scales
    // with the square of this value, so lowering it is the cheapest
    // accuracy/speed trade available; 3.0 matches the reference rasteriser.
    float sigma_radius;
};

// splatData holds kTexelsPerSplat consecutive texels per splat, and its width
// is a whole number of splats, so a splat never straddles a row.
static GaussianSplat readSplat(
    metal::texture2d<float> splatData, uint index, uint width)
{
    const uint texel = index * 3u;
    const uint2 origin = uint2(texel % width, texel / width);

    const float4 a = splatData.read(origin);
    const float4 b = splatData.read(origin + uint2(1, 0));
    const float4 c = splatData.read(origin + uint2(2, 0));

    GaussianSplat splat;
    splat.position = a.xyz;
    splat.opacity = a.w;
    splat.scale = b.xyz;
    splat.quat = c;
    return splat;
}

// Sigma = M * M^T with M = R * diag(s), i.e. column i of the rotation matrix
// scaled by s[i]. float3x3() takes columns.
static metal::float3x3 computeCov3D(float3 s, float4 q)
{
    const float x = q.x;
    const float y = q.y;
    const float z = q.z;
    const float w = q.w;

    const metal::float3x3 m = metal::float3x3(
        float3(1.0 - 2.0 * (y * y + z * z),
               2.0 * (x * y + w * z),
               2.0 * (x * z - w * y)) * s.x,
        float3(2.0 * (x * y - w * z),
               1.0 - 2.0 * (x * x + z * z),
               2.0 * (y * z + w * x)) * s.y,
        float3(2.0 * (x * z + w * y),
               2.0 * (y * z - w * x),
               1.0 - 2.0 * (x * x + y * y)) * s.z);

    return m * metal::transpose(m);
}

static float3 computeCov2D(
    float3 position, metal::float3x3 Vrk,
    constant GaussianSplatUniforms & u, thread float & compensation)
{
    const float tanFovy = metal::tan(u.fovy * 0.5);
    const float tanFovx = tanFovy * u.vpsize.x / u.vpsize.y;
    const float focalY = u.vpsize.y / (2.0 * tanFovy);
    const float focalX = u.vpsize.x / (2.0 * tanFovx);

    float4 t4 = u.viewmatrix * float4(position, 1.0);
    float3 t = t4.xyz;
    const float limx = 1.3 * tanFovx;
    const float limy = 1.3 * tanFovy;
    t.x = metal::clamp(t.x / t.z, -limx, limx) * t.z;
    t.y = metal::clamp(t.y / t.z, -limy, limy) * t.z;

    const metal::float3x3 J = metal::float3x3(
        float3(focalX / t.z, 0.0, -(focalX * t.x) / (t.z * t.z)),
        float3(0.0, focalY / t.z, -(focalY * t.y) / (t.z * t.z)),
        float3(0.0));
    const metal::float3x3 view3 = metal::float3x3(
        u.viewmatrix[0].xyz, u.viewmatrix[1].xyz, u.viewmatrix[2].xyz);
    const metal::float3x3 T = metal::transpose(view3) * J;
    metal::float3x3 cov = metal::transpose(T) * Vrk * T;

    const float detFitted = (cov[0][0] + u.fitted_variance) * (cov[1][1] + u.fitted_variance) -
        cov[0][1] * cov[0][1];
    cov[0][0] += u.eps2d;
    cov[1][1] += u.eps2d;
    const float detBlur = cov[0][0] * cov[1][1] - cov[0][1] * cov[0][1];
    compensation = u.fitted_variance < u.eps2d ?
        metal::sqrt(metal::max(detFitted / detBlur, 0.0)) : 1.0;
    return float3(cov[0][0], cov[0][1], cov[1][1]);
}

vertex GaussianSplatOut gsplat_vp(
    GaussianSplatIn in [[stage_in]],
    constant GaussianSplatUniforms & u [[buffer(CONST_SLOT_START)]],
    metal::texture2d<float> splatData [[texture(0)]])
{
    const GaussianSplat splat = readSplat(
        splatData, uint(in.splatIndex), uint(u.splat_data_size.x));

    GaussianSplatOut out;
    const float4 clip = u.projmatrix * float4(splat.position, 1.0);

    // Behind the camera the manual perspective divide below would wrap the
    // splat onto the opposite side of the screen, so discard it here instead.
    if (clip.w <= 0.0) {
        out.position = float4(0.0, 0.0, 2.0, 1.0);
        out.color = float4(0.0);
        out.localCoord = float2(0.0);
        return out;
    }
    const float3 projected = clip.xyz / clip.w;

    float compensation = 0.0;
    const float3 cov = computeCov2D(
        splat.position, computeCov3D(splat.scale, splat.quat), u, compensation);

    out.color = float4(in.color, splat.opacity);
    // A filter wider than the opacities allow for spreads the splat over more
    // pixels; see trainedFilter() in splat_view.hpp.
    out.color.a *= compensation;

    const float alphaCutoff = 1.0 / 255.0;
    if (out.color.a < alphaCutoff) {
        out.position = float4(0.0, 0.0, 2.0, 1.0);
        out.localCoord = float2(0.0);
        return out;
    }

    // alpha = opacity * exp(-r^2 / 2). Pixels beyond this radius would be
    // discarded by the fragment shader, so do not rasterise them in the first
    // place. This is exact with respect to the shader's alpha cutoff and can
    // shrink low-opacity splats substantially below the configured sigma cap.
    const float visibleRadius = metal::min(
        u.sigma_radius,
        metal::sqrt(2.0 * metal::log(out.color.a / alphaCutoff)));

    // The half spread of the eigenvalues, sqrt(mid^2 - det) rewritten so that
    // it adds rather than subtracts: for a nearly axis-aligned ellipse mid^2
    // and det are large and close, and their difference was mostly rounding.
    const float mid = 0.5 * (cov.x + cov.z);
    const float halfDifference = 0.5 * (cov.x - cov.z);
    const float root = metal::sqrt(halfDifference * halfDifference + cov.y * cov.y);
    const float lambda1 = metal::max(mid + root, 0.01);
    const float lambda2 = metal::max(mid - root, 0.01);

    // The major axis, from whichever row of Sigma - lambda1 I does not cancel
    // lambda1 against the larger diagonal entry. (b, lambda1 - a) alone does
    // when a > c: for a nearly axis-aligned ellipse that difference is smaller
    // than the rounding in lambda1, which swung the axis by degrees.
    float2 axis1 = halfDifference >= 0.0 ?
        float2(halfDifference + root, cov.y) : float2(cov.y, root - halfDifference);
    const float axisLength = metal::length(axis1);
    axis1 = axisLength > 0.0 ? axis1 / axisLength : float2(1.0, 0.0);
    const float2 axis2 = float2(-axis1.y, axis1.x);

    const float2 pixelOffset =
        in.corner.x * axis1 * (visibleRadius * metal::sqrt(lambda1)) +
        in.corner.y * axis2 * (visibleRadius * metal::sqrt(lambda2));
    const float2 ndcOffset = pixelOffset * 2.0 / u.vpsize.xy;

    out.position = float4(projected.xy + ndcOffset, projected.z, 1.0);
    out.localCoord = in.corner * visibleRadius;
    return out;
}

// The vertex program for GPU preparation, which writes every instance already
// projected (gather_instances in gsplat_prepare.metal). Everything gsplat_vp
// derives per vertex arrives per instance, so this only places the corner.
struct GaussianSplatProjectedIn
{
    float4 centreRadius [[attribute(8)]];   // NDC centre and depth, visible radius
    float4 axes         [[attribute(9)]];   // scaled ellipse axes in NDC
    float4 color        [[attribute(3)]];   // rgb, compensated opacity
    float2 corner       [[attribute(10)]];  // quad corner in [-1, 1]
};

vertex GaussianSplatOut gsplat_projected_vp(GaussianSplatProjectedIn in [[stage_in]])
{
    GaussianSplatOut out;
    out.position = float4(
        in.centreRadius.xy + in.corner.x * in.axes.xy + in.corner.y * in.axes.zw,
        in.centreRadius.z, 1.0);
    out.color = in.color;
    out.localCoord = in.corner * in.centreRadius.w;
    return out;
}

fragment half4 gsplat_fp(GaussianSplatOut in [[stage_in]])
{
    const float power = -0.5 * metal::dot(in.localCoord, in.localCoord);
    const float alpha = metal::min(0.99, in.color.a * metal::exp(power));
    if (alpha < (1.0 / 255.0)) {
        metal::discard_fragment();
    }
    // Premultiplied alpha; see the GLSL fragment shader for why.
    return half4(half3(in.color.rgb * alpha), half(alpha));
}

// 2D discs (TYPE_2DGS), prepared as ProjectedSurfel by reproject_surfels in
// gsplat_prepare.metal; counterpart of ../GLSL/gsplat_surfel.{vert,frag}.
// Pixel coordinates follow the 2DGS reference: centres on integers, rows
// counted upwards from the bottom of the viewport.
struct SurfelIn
{
    float4 tuTvx            [[attribute(8)]];   // T_u, T_v.x
    float4 tvyzTwxy         [[attribute(9)]];   // T_v.yz, T_w.xy
    float4 twzFilterBoxMinX [[attribute(10)]];  // T_w.z, filter centre, box min x
    float4 boxMinYMaxDepth  [[attribute(11)]];  // box min y, box max, NDC depth
    float4 color            [[attribute(3)]];   // rgb, opacity
    float2 corner           [[attribute(12)]];  // quad corner in [-1, 1]
};

struct SurfelOut
{
    float4 position [[position]];
    float3 tu;
    float3 tv;
    float3 tw;
    float2 filterCentre;
    float2 pixel;
    float4 color;
    // Uniforms of the vertex program, handed on: Ogre writes a fragment
    // program's parameters too, but one block per pass keeps it simpler.
    float eps2d [[flat]];
    float nearDepth [[flat]];
};

// Bound by name; see GaussianSplatUniforms.
struct SurfelUniforms
{
    float4 vpsize;
    float eps2d;
    float near_depth;
};

vertex SurfelOut gsplat_surfel_vp(
    SurfelIn in [[stage_in]],
    constant SurfelUniforms & u [[buffer(CONST_SLOT_START)]])
{
    // The box holds the pixel centres to draw; its edges move out half a pixel
    // to cover whole pixels, and are held to the viewport.
    const float2 low = float2(-0.5);
    const float2 high = u.vpsize.xy - 0.5;
    const float2 boxMin = metal::clamp(float2(in.twzFilterBoxMinX.w, in.boxMinYMaxDepth.x) - 0.5,
        low, high);
    const float2 boxMax = metal::clamp(in.boxMinYMaxDepth.yz + 0.5, low, high);
    const float2 pixel = metal::mix(boxMin, boxMax, in.corner * 0.5 + 0.5);

    SurfelOut out;
    out.position = float4((pixel + 0.5) * 2.0 / u.vpsize.xy - 1.0, in.boxMinYMaxDepth.w, 1.0);
    out.tu = in.tuTvx.xyz;
    out.tv = float3(in.tuTvx.w, in.tvyzTwxy.xy);
    out.tw = float3(in.tvyzTwxy.zw, in.twzFilterBoxMinX.x);
    out.filterCentre = in.twzFilterBoxMinX.yz;
    out.pixel = pixel;
    out.color = in.color;
    out.eps2d = u.eps2d;
    out.nearDepth = u.near_depth;
    return out;
}

// surfelAlpha() in splat_view.hpp at this fragment's pixel centre.
fragment half4 gsplat_surfel_fp(SurfelOut in [[stage_in]])
{
    const float3 k = in.pixel.x * in.tw - in.tu;
    const float3 l = in.pixel.y * in.tw - in.tv;
    const float3 p = metal::cross(k, l);
    if (p.z == 0.0) {
        metal::discard_fragment();
    }
    const float2 uv = p.xy / p.z;
    float rho = metal::dot(uv, uv);
    if (in.eps2d > 0.0) {
        const float2 d = in.filterCentre - in.pixel;
        rho = metal::min(rho, metal::dot(d, d) / in.eps2d);
    }
    const float depth = metal::dot(float3(uv, 1.0), in.tw);
    if (depth < in.nearDepth) {
        metal::discard_fragment();
    }
    const float alpha = metal::min(0.99, in.color.a * metal::exp(-0.5 * rho));
    if (alpha < (1.0 / 255.0)) {
        metal::discard_fragment();
    }
    return half4(half3(in.color.rgb * alpha), half(alpha));
}
