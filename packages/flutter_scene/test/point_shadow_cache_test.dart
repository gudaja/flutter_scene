// Covers PointShadowCache planning (LMP-2): a point light's cached static
// faces re-render only when the light or the static caster set changes, never
// for a camera move (the camera is not part of the key), and entries of lights
// that stop casting are dropped.

import 'package:flutter_scene/scene.dart';
import 'package:scene_world_3d/src/render/point_shadow.dart';
import 'package:scene_world_3d/src/render/point_shadow_cache.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:vector_math/vector_math.dart';

PointLightComponent _point(Vector3 at) {
  final node = Node(localTransform: Matrix4.translation(at));
  final component = PointLightComponent(
    PointLight(range: 6.0, castsShadow: true),
  );
  node.addComponent(component);
  return component;
}

/// Plans one frame and returns which casters refresh.
List<bool> _frame(
  PointShadowCache cache,
  List<PointLightComponent> points, {
  int signature = 7,
  int resolution = 1024,
}) {
  final frame = collectPointShadows(points)!;
  final keys = [
    for (var i = 0; i < frame.casters.length; i++)
      pointShadowKeyOf(frame, i, signature, resolution),
  ];
  return [for (final (_, refresh) in cache.plan(frame.casters, keys)) refresh];
}

void main() {
  test('first frame renders, later frames reuse (camera is not an input)', () {
    final cache = PointShadowCache();
    final a = _point(Vector3(1, 2.4, 0));
    final b = _point(Vector3(4, 2.4, 0));
    expect(_frame(cache, [a, b]), [true, true]);
    // A moving camera changes nothing the key reads: no refresh.
    for (var i = 0; i < 5; i++) {
      expect(_frame(cache, [a, b]), [false, false]);
    }
    expect(cache.refreshCount, 2);
  });

  test('light move, range, near, channels, static set, resolution refresh', () {
    final cache = PointShadowCache();
    final a = _point(Vector3(1, 2.4, 0));
    final b = _point(Vector3(4, 2.4, 0));
    _frame(cache, [a, b]);

    a.node.localTransform = Matrix4.translation(Vector3(1.5, 2.4, 0));
    expect(_frame(cache, [a, b]), [true, false]);

    b.light.range = 8.0;
    expect(_frame(cache, [a, b]), [false, true]);

    a.light.shadowNear = 0.2;
    expect(_frame(cache, [a, b]), [true, false]);

    b.light.shadowCasterChannelMask = 0x01;
    expect(_frame(cache, [a, b]), [false, true]);

    // A static caster appeared, moved, or vanished: every light refreshes.
    expect(_frame(cache, [a, b], signature: 8), [true, true]);

    expect(_frame(cache, [a, b], signature: 8, resolution: 512), [true, true]);
    expect(_frame(cache, [a, b], signature: 8, resolution: 512), [
      false,
      false,
    ]);
  });

  test('a light hidden for a while returns without a re-render; past '
      'capacity the least recently cast is evicted', () {
    final cache = PointShadowCache()..capacity = 2;
    final a = _point(Vector3(1, 2.4, 0));
    final b = _point(Vector3(4, 2.4, 0));
    final c = _point(Vector3(7, 2.4, 0));
    _frame(cache, [a, b]);
    b.light.castsShadow = false; // hidden (e.g. while the camera moves)
    expect(_frame(cache, [a, b]), [false]);
    expect(cache.entryCount, 2);
    b.light.castsShadow = true;
    expect(_frame(cache, [a, b]), [false, false], reason: 'kept, no refresh');
    // c casts instead of a: a (least recently cast) is evicted at capacity 2.
    a.light.castsShadow = false;
    expect(_frame(cache, [a, b, c]), [false, true]);
    expect(cache.entryCount, 2);
    a.light.castsShadow = true;
    c.light.castsShadow = false;
    expect(_frame(cache, [a, b, c]), [true, false]);
  });

  test('an entry whose refresh was abandoned renders again', () {
    final cache = PointShadowCache();
    final a = _point(Vector3(1, 2.4, 0));
    final frame = collectPointShadows([a])!;
    final key = pointShadowKeyOf(frame, 0, 7, 1024);
    final (entry, refresh) = cache.plan(frame.casters, [key]).single;
    expect(refresh, isTrue);
    entry.hasContent = false; // a sliced warm-up skipped casters
    expect(cache.plan(frame.casters, [key]).single.$2, isTrue);
  });
}
