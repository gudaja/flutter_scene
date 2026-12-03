// Cloud shadow on the ground (home3d WR-86b′): the sun's direct light dimmed
// by a drifting cloud layer, read per fragment from the fbm of
// cloud_noise.glsl on a horizontal plane. Packed by
// DirectionalLight.cloudShadow into FragInfo (cloud_shadow,
// cloud_shadow_offset, cloud_shadow_params); strength 0 (the default) returns
// 1 without evaluating the noise.
//
// Plane point = world.xz * scale + offset, where the app folds the sun
// direction, the layer height and the wind drift into the offset, so the
// shadow falls where the cloud in the sun's direction is. Only the lowest
// octaves are evaluated (the rest read as their mean), since a cloud
// shadow's edge is soft anyway.

#ifndef CLOUD_SHADOW_GLSL_
#define CLOUD_SHADOW_GLSL_

#include <cloud_noise.glsl>

// Direct-sun visibility 0..1 under the cloud layer at [world_pos].
float CloudShadow(highp vec3 world_pos) {
  highp vec4 params = frag_info.cloud_shadow_params;
  if (params.x <= 0.0) {
    return 1.0;
  }
  highp vec4 s = frag_info.cloud_shadow;
  highp vec4 o = frag_info.cloud_shadow_offset;
  highp vec2 p = world_pos.xz * s.xy + o.xy;
  highp float n = CloudNoiseFbm(p, 0.0, int(params.y));
  float dens = smoothstep(s.z - s.w, s.z + s.w, n);
  float alpha = clamp(dens * o.z + o.w, 0.0, 1.0);
  return 1.0 - params.x * (1.0 - exp(-4.5 * alpha));
}

#endif  // CLOUD_SHADOW_GLSL_
