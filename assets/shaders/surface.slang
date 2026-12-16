// UsdPreviewSurface (design 0005, "Shading"): reading a material's inputs,
// and its BRDF. `crates/renderer/src/reference.rs` computes the same in
// Rust, function for function, for the tests to compare with.

module surface;

import heap;
import scene_data;

// The least perceptual roughness shaded, as the reference's MIN_ROUGHNESS:
// GGX's distribution is a spike at 0, which floats can't represent.
static const float MIN_ROUGHNESS = 0.045;

// π.
static const float PI = 3.14159265358979;

// A fragment's texture coordinates, in both UV sets.
public struct Uvs
{
    // UV set 0.
    public float2 uv0;
    // UV set 1.
    public float2 uv1;
};

// What `input` reads at `uvs`: its constant if it has no texture, or else
// its texture, sampled at its UV set's coordinates after its transform,
// scaled and biased, then its channel in the first component, or RGB in
// the first three. Only a fragment shader can call it, since it samples
// with implicit derivatives. Every input of a draw names the same
// textures, so the indices are uniform.
public float4 readInput(GpuInput input, Uvs uvs)
{
    if (input.texture == NO_TEXTURE)
    {
        return input.constant;
    }
    float3 uv = float3(input.uvSet == 0 ? uvs.uv0 : uvs.uv1, 1.0);
    float2 transformed = float2(dot(input.uvRowU.xyz, uv), dot(input.uvRowV.xyz, uv));
    ResourceIndex<Texture2D<float4>> texture = { input.texture };
    SamplerIndex sampler = { input.sampler };
    float4 value = texture.get().Sample(sampler.get(), transformed) * input.scale + input.bias;
    switch (input.channel)
    {
    case 0:
        return float4(value.x, 0.0, 0.0, 0.0);
    case 1:
        return float4(value.y, 0.0, 0.0, 0.0);
    case 2:
        return float4(value.z, 0.0, 0.0, 0.0);
    case 3:
        return float4(value.w, 0.0, 0.0, 0.0);
    default:
        return float4(value.xyz, 0.0);
    }
}

// A surface's inputs at a point, read from their constants or textures,
// with vertex colours applied, as the reference's SurfacePoint.
public struct SurfacePoint
{
    // The diffuse colour, linear RGB.
    public float3 diffuse;
    // The emitted radiance, linear RGB, in nits.
    public float3 emissive;
    // Whether `specular` is used, rather than `metallic`.
    public bool specularWorkflow;
    // The specular colour, in the specular workflow.
    public float3 specular;
    // How metallic it is, in the metallic workflow.
    public float metallic;
    // The perceptual roughness.
    public float roughness;
    // The index of refraction, in the metallic workflow.
    public float ior;
    // Ambient occlusion.
    public float occlusion;
    // The opacity, which the masked and blended alpha modes use.
    public float opacity;
};

// `material`'s inputs at `uvs`, with the vertex colour `colour`
// multiplying diffuse colour and opacity, as glTF defines.
public SurfacePoint readSurface(GpuMaterial material, Uvs uvs, float4 colour)
{
    SurfacePoint surface;
    surface.diffuse = readInput(material.diffuseColor, uvs).xyz * colour.rgb;
    surface.emissive = readInput(material.emissiveColor, uvs).xyz;
    surface.specularWorkflow = material.specularWorkflow != 0;
    surface.specular = readInput(material.specularColor, uvs).xyz;
    surface.metallic = readInput(material.metallic, uvs).x;
    surface.roughness = readInput(material.roughness, uvs).x;
    surface.ior = material.ior;
    surface.occlusion = readInput(material.occlusion, uvs).x;
    surface.opacity = readInput(material.opacity, uvs).x * colour.a;
    return surface;
}

// The reflectance at normal incidence, and the diffuse colour, of a
// surface. In the metallic workflow, F0 comes from the index of
// refraction, mixed towards the diffuse colour by metallic, which scales
// diffuse by 1 - metallic.
public struct Reflectances
{
    // F0.
    public float3 f0;
    // The diffuse colour.
    public float3 diffuse;
};

// `surface`'s reflectances.
Reflectances reflectances(SurfacePoint surface)
{
    Reflectances result;
    if (surface.specularWorkflow)
    {
        result.f0 = surface.specular;
        result.diffuse = surface.diffuse;
    }
    else
    {
        float dielectric = (surface.ior - 1.0) / (surface.ior + 1.0);
        result.f0 = lerp(float3(dielectric * dielectric), surface.diffuse, surface.metallic);
        result.diffuse = surface.diffuse * (1.0 - surface.metallic);
    }
    return result;
}

// GGX's α for `roughness`: its square, after clamping.
float alpha(float roughness)
{
    float clamped = clamp(roughness, MIN_ROUGHNESS, 1.0);
    return clamped * clamped;
}

// Schlick's Fresnel for `f0`, at the cosine `cosine` between the view
// and half vectors.
float3 fresnel(float3 f0, float cosine)
{
    float x = saturate(1.0 - cosine);
    float x2 = x * x;
    return f0 + (1.0 - f0) * (x2 * x2 * x);
}

// Karis' analytic approximation of the split-sum term, for the perceptual
// roughness `roughness` and the cosine `nDotV` between the normal and the
// view: the scale and bias of F0 that give the reflectance of uniform
// light.
float2 environmentBrdf(float roughness, float nDotV)
{
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = clamp(roughness, MIN_ROUGHNESS, 1.0) * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * nDotV)) * r.x + r.y;
    return float2(-1.04 * a004 + r.z, 1.04 * a004 + r.w);
}

// The fraction of uniform light `surface`'s specular lobe reflects, seen
// at the cosine `nDotV` to the normal, clamped to [0, 1], which the
// approximation strays just outside for rough dielectrics.
float3 specularAlbedo(SurfacePoint surface, Reflectances reflectance, float nDotV)
{
    float2 scaleBias = environmentBrdf(surface.roughness, nDotV);
    return saturate(reflectance.f0 * scaleBias.x + scaleBias.y);
}

// `surface`'s BRDF times the cosine to the light, for unit directions to
// the light and the viewer: GGX specular, with height-correlated Smith
// visibility and Schlick's Fresnel, and Lambertian diffuse weighted by
// what the specular lobe doesn't reflect of uniform light.
public float3 brdfCosine(SurfacePoint surface, float3 normal, float3 toLight, float3 toViewer)
{
    float nDotL = dot(normal, toLight);
    float nDotV = max(dot(normal, toViewer), 1e-4);
    if (nDotL <= 0.0)
    {
        return float3(0.0);
    }
    float3 sum = toLight + toViewer;
    float sumLength = length(sum);
    float3 halfVector = sumLength > 0.0 ? sum / sumLength : normal;
    float nDotH = max(dot(normal, halfVector), 0.0);
    float vDotH = max(dot(toViewer, halfVector), 0.0);
    Reflectances reflectance = reflectances(surface);
    float a = alpha(surface.roughness);
    float a2 = a * a;
    float d = nDotH * nDotH * (a2 - 1.0) + 1.0;
    float distribution = a2 / (PI * d * d);
    float visibility = 0.5 / (nDotL * sqrt(nDotV * nDotV * (1.0 - a2) + a2)
        + nDotV * sqrt(nDotL * nDotL * (1.0 - a2) + a2));
    float3 specular = fresnel(reflectance.f0, vDotH) * (distribution * visibility);
    float3 diffuse = reflectance.diffuse / PI * (1.0 - specularAlbedo(surface, reflectance, nDotV));
    return (diffuse + specular) * nDotL;
}

// The radiance `surface` reflects towards `toViewer` from uniform ambient
// light, `sky` above the horizon and `ground` below, scaled by occlusion.
// Diffuse uses the hemisphere's irradiance for the normal, and specular
// the radiance in the reflected direction.
public float3 ambient(SurfacePoint surface, float3 normal, float3 toViewer, float3 sky, float3 ground)
{
    float nDotV = max(dot(normal, toViewer), 1e-4);
    Reflectances reflectance = reflectances(surface);
    float3 specular = specularAlbedo(surface, reflectance, nDotV);
    // A uniform sky above the horizon and ground below give a normal
    // tilted up by θ an irradiance of π times their mix by (1 + cos θ) / 2.
    float3 irradianceMix = lerp(ground, sky, 0.5 + 0.5 * normal.y);
    float3 reflected = normalize(2.0 * nDotV * normal - toViewer);
    float3 reflectedRadiance = reflected.y >= 0.0 ? sky : ground;
    return (reflectance.diffuse * irradianceMix * (1.0 - specular) + specular * reflectedRadiance)
        * surface.occlusion;
}
