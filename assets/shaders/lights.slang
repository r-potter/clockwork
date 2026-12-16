// Punctual lights (design 0005, "Shading"), in photometric units, so a
// surface's outgoing radiance is in nits. The reference's `incident`
// computes the same from the snapshot's lights, rather than from GpuLight's
// precomputed values.

module lights;

import scene_data;

// The least squared distance to a point or spot light, in square metres,
// as the reference's MIN_SQUARED_DISTANCE, so a surface at the light isn't
// infinitely bright.
static const float MIN_SQUARED_DISTANCE = 1e-4;

// The light a punctual light gives a point.
public struct Incident
{
    // The unit direction from the point to the light.
    public float3 toLight;
    // The illuminance on a surface facing the light, by colour, in lux.
    public float3 illuminance;
};

// The light `light` gives `position`: a directional light's illuminance,
// or a point or spot light's intensity over the squared distance, with
// KHR_lights_punctual's range window and, for a spot light, its cone
// attenuation.
public Incident incident(GpuLight light, float3 position)
{
    Incident result;
    if (light.kind == LIGHT_DIRECTIONAL)
    {
        result.toLight = -light.direction;
        result.illuminance = light.colour;
        return result;
    }
    float3 offset = light.position - position;
    float squared = dot(offset, offset);
    float distance = sqrt(squared);
    result.toLight = distance > 0.0 ? offset / distance : -light.direction;
    float ratio = distance * light.inverseRange;
    float ratio2 = ratio * ratio;
    float window = saturate(1.0 - ratio2 * ratio2);
    // A point light's cone scale is 0 and offset 1, so its cone is 1.
    float cone = saturate(dot(light.direction, -result.toLight) * light.coneScale + light.coneOffset);
    result.illuminance = light.colour
        * (window * window * cone * cone / max(squared, MIN_SQUARED_DISTANCE));
    return result;
}
