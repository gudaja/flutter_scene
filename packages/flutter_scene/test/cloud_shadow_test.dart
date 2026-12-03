import 'dart:io';

import 'package:flutter_scene/scene.dart';
import 'package:flutter_scene/src/material/engine_lighting.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('CloudShadow packs three vec4s at the end of FragInfo', () {
    final out = List<double>.filled(
      EngineLightingUniforms.fragInfoFloatCount,
      -1,
    );
    CloudShadow(
      scaleX: -0.002,
      scaleZ: 0.003,
      offsetX: 1.5,
      offsetZ: -2.5,
      threshold: 0.6,
      softness: 0.04,
      gain: 0.8,
      bias: 0.1,
      strength: 0.9,
      octaves: 2,
    ).packInto(out, EngineLightingUniforms.cloudShadowIndex);
    expect(
      EngineLightingUniforms.cloudShadowIndex + 12,
      EngineLightingUniforms.fragInfoFloatCount,
    );
    expect(out.sublist(EngineLightingUniforms.cloudShadowIndex), [
      -0.002, 0.003, 0.6, 0.04, //
      1.5, -2.5, 0.8, 0.1, //
      0.9, 2.0, 0.0, 0.0,
    ]);
    expect(out[EngineLightingUniforms.cloudShadowIndex - 1], -1);
  });

  test('DirectionalLight has no cloud shadow by default', () {
    expect(DirectionalLight().cloudShadow, isNull);
  });

  test(
    'FragInfo block ends with the cloud shadow vec4s (std140 float count)',
    () {
      final src = File('shaders/material_scene_inputs.glsl').readAsStringSync();
      final block = src.substring(
        src.indexOf('uniform FragInfo {'),
        src.indexOf('frag_info;'),
      );
      final fields = RegExp(
        r'^\s*(?:highp |mediump )?(\w+) (\w+)(\[\d+\])?;',
        multiLine: true,
      ).allMatches(block).map((m) => m.group(2)).toList();
      expect(fields.sublist(fields.length - 4), [
        'camera_position',
        'cloud_shadow',
        'cloud_shadow_offset',
        'cloud_shadow_params',
      ]);
    },
  );
}
