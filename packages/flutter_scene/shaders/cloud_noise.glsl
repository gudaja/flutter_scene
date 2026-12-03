// Cloud-layer value-noise fbm (home3d WR-86b′), shared by the cloud shadow
// (cloud_shadow.glsl) and a `.fmat` sky that draws the same clouds
// (`#include <cloud_noise.glsl>` inside the block). Needs no uniforms.
//
// The integer hash equals the app's Dart `_hash(x, y) & 0xffff`: the 31-bit
// masks keep only low bits, which wrapping int32 arithmetic preserves, so a
// sky computed here and one baked on the CPU show the same cloud shapes.

#ifndef CLOUD_NOISE_GLSL_
#define CLOUD_NOISE_GLSL_

// Integer hash -> 0..1.
highp float CloudNoiseHash(int x, int y) {
  int h = (x * 374761393 + y * 668265263) & 0x7fffffff;
  h = ((h ^ (h >> 13)) * 1274126177) & 0x7fffffff;
  h = h ^ (h >> 16);
  return float(h & 0xffff) * (1.0 / 65535.0);
}

// Value noise 0..1 with a smoothstep interpolant.
highp float CloudNoiseValue(highp vec2 p) {
  highp vec2 f = floor(p);
  int xi = int(f.x);
  int yi = int(f.y);
  highp vec2 t = p - f;
  t = t * t * (3.0 - 2.0 * t);
  highp float a = CloudNoiseHash(xi, yi);
  highp float b = CloudNoiseHash(xi + 1, yi);
  highp float c = CloudNoiseHash(xi, yi + 1);
  highp float d = CloudNoiseHash(xi + 1, yi + 1);
  return a + (b - a) * t.x + (c - a) * t.y + (a - b - c + d) * t.x * t.y;
}

// Five-octave fbm 0..1. Octave k reads p * 2^k + (17.3k, -9.1k), p rotated by
// ~37 degrees per octave. An octave fades to its mean 0.5 as its frequency
// times [footprint] (a pixel's size in noise units) goes 0.3 -> 0.9, and
// octaves from [octaves] on read as the mean outright.
highp float CloudNoiseFbm(highp vec2 p, highp float footprint, int octaves) {
  highp float sum = 0.0;
  highp float amp = 0.5;
  highp float f = 1.0;
  for (int k = 0; k < 5; k++) {
    highp float fade = 0.0;
    if (k < octaves) {
      fade = footprint <= 0.0 ? 1.0
                              : 1.0 - smoothstep(0.3, 0.9, footprint * f);
    }
    highp float n = 0.5;
    if (fade > 0.0) {
      n = CloudNoiseValue(
          vec2(p.x * f + float(k) * 17.3, p.y * f - float(k) * 9.1));
    }
    sum += amp * (0.5 + (n - 0.5) * fade);
    p = vec2(0.8 * p.x - 0.6 * p.y, 0.6 * p.x + 0.8 * p.y);
    amp *= 0.5;
    f *= 2.0;
  }
  return sum / (1.0 - 0.03125);
}

#endif  // CLOUD_NOISE_GLSL_
