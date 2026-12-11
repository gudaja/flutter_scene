// PointShadowCache.retainCapacity / Scene.pointShadowCacheCapacity: a point
// light whose shadow turns off for a while (an app that hides lamp shadows
// while the camera moves) keeps its cached faces and returns without
// re-rendering them.
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
// ignore: implementation_imports
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
// ignore: implementation_imports
import 'package:scene_world_3d/src/render/point_shadow.dart';
// ignore: implementation_imports
import 'package:scene_world_3d/src/render/render_scene.dart';
// ignore: implementation_imports
import 'package:scene_world_3d/src/render/shadow_cache.dart';
import 'package:vector_math/vector_math.dart';

import '../support/gpu_available.dart';

class _StubGeometry extends Geometry {
  @override
  void bind(
    gpu.RenderPass pass,
    TransientWriter transientsBuffer,
    Matrix4 modelTransform,
    Matrix4 cameraTransform,
    Vector3 cameraPosition, {
    gpu.Shader? shaderOverride,
    double depthBias = 0.0,
  }) {
    throw UnsupportedError('Stub geometry is not renderable');
  }
}

class _StubMaterial extends Material {
  @override
  bool get drawsOpaque => true;

  @override
  void bind(
    gpu.RenderPass pass,
    TransientWriter transientsBuffer,
    Lighting lighting,
  ) {
    throw UnsupportedError('Stub material is not renderable');
  }
}

final class _FakeTexture extends gpu.Texture {
  _FakeTexture(this.label);

  final String label;

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

RenderItem _staticCaster(Vector3 center) {
  final item = RenderItem(geometry: _StubGeometry(), material: _StubMaterial())
    ..visible = true
    ..shadowStatic = true;
  item.worldTransform.setTranslation(center);
  item.worldBounds = Aabb3.minMax(
    center - Vector3.all(0.5),
    center + Vector3.all(0.5),
  );
  return item;
}

PointLightComponent _point(Vector3 at) {
  final component = PointLightComponent(
    PointLight(castsShadow: true, shadowMapResolution: 128, range: 10.0),
  );
  Node(localTransform: Matrix4.translation(at)).addComponent(component);
  return component;
}

PointShadowCachePlan _plan(
  PointShadowCache cache,
  List<PointLightComponent> points,
  List<RenderItem> items,
) {
  var signature = 0;
  for (final item in items) {
    signature = 0x3fffffff & (signature * 31 + hashStaticShadowItem(item));
  }
  return cache.plan(
    pointShadows: collectPointShadows(points)!,
    items: items,
    hasStaticShadowCasters: true,
    staticSignature: signature,
  );
}

/// Plans [points] until each caches its faces, then gives each entry fake
/// tiles, as the shadow pass would after rendering them.
void _cacheAll(
  PointShadowCache cache,
  List<PointLightComponent> points,
  List<RenderItem> items,
) {
  for (var i = 0; i <= PointShadowCache.stillFramesBeforeCaching; i++) {
    _plan(cache, points, items);
  }
  for (final point in points) {
    cache.entryFor(point)!
      ..tiles.setAll(0, [_FakeTexture('0-3'), _FakeTexture('4-5')])
      ..hasContent = true;
  }
}

/// A floor and a static box under a shadow-casting point light, never paced.
(Scene, PointLight) _litScene(int capacity) {
  final light = PointLight(intensity: 20, range: 8, castsShadow: true);
  Node box(Vector3 at) => Node(
    mesh: Mesh(
      CuboidGeometry(Vector3.all(0.6)),
      PhysicallyBasedMaterial()..roughnessFactor = 1.0,
    ),
    localTransform: Matrix4.translation(at),
  )..shadowStatic = true;
  final scene = Scene()
    ..maxGpuFramesInFlight = 0
    ..pointShadowCacheCapacity = capacity
    ..add(
      Node(
        mesh: Mesh(
          PlaneGeometry(width: 8, depth: 8),
          PhysicallyBasedMaterial()..roughnessFactor = 1.0,
        ),
      )..shadowStatic = true,
    )
    ..add(box(Vector3(0.6, 0.3, 0)))
    ..add(
      Node(localTransform: Matrix4.translation(Vector3(0, 2, 0)))
        ..addComponent(PointLightComponent(light)),
    );
  return (scene, light);
}

/// Renders [scene] from an orbiting camera and returns the shadow pass draws.
int _shadowDraws(Scene scene, int frame) {
  final angle = frame * 0.2;
  final recorder = ui.PictureRecorder();
  scene.render(
    PerspectiveCamera(
      position: Vector3(4 * math.sin(angle), 3, 4 * math.cos(angle)),
      target: Vector3.zero(),
    ),
    ui.Canvas(recorder),
    viewport: const ui.Rect.fromLTWH(0, 0, 64, 64),
    pixelRatio: 1.0,
  );
  recorder.endRecording().dispose();
  var draws = 0;
  for (final view in scene.renderStats.latest!.views) {
    for (final pass in view.passes) {
      if (pass.name == 'ShadowPass') draws += pass.counters.draws;
    }
  }
  return draws;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final noGpu = gpuAvailable()
      ? null
      : 'Requires a GPU device: --enable-impeller --enable-flutter-gpu.';

  test(
    'retainCapacity defaults to 0: a light that stops casting is evicted',
    () {
      expect(PointShadowCache().retainCapacity, 0);
      final a = _point(Vector3(0, 3, 0));
      final b = _point(Vector3(4, 3, 0));
      final items = [_staticCaster(Vector3(0, 1, 0))];
      final cache = PointShadowCache();
      _cacheAll(cache, [a, b], items);
      _plan(cache, [b], items);
      expect(cache.entryFor(a), isNull);
    },
  );

  test('a light that stops casting keeps its faces and returns without a '
      're-render', () {
    final a = _point(Vector3(0, 3, 0));
    final b = _point(Vector3(4, 3, 0));
    final items = [_staticCaster(Vector3(0, 1, 0))];
    final cache = PointShadowCache()..retainCapacity = 2;
    _cacheAll(cache, [a, b], items);
    final kept = cache.entryFor(a)!.tiles.toList();

    for (var frame = 0; frame < 3; frame++) {
      _plan(cache, [b], items);
      expect(cache.entryFor(a)!.tiles, kept);
    }
    final back = _plan(cache, [a, b], items).tiles.first;
    expect(back.cached, isTrue);
    expect(back.renderTile, isFalse);
    expect(cache.entryFor(a)!.tiles, kept);
  });

  test('retained lights beyond the capacity go, least recently cast first', () {
    final a = _point(Vector3(0, 3, 0));
    final b = _point(Vector3(4, 3, 0));
    final c = _point(Vector3(-4, 3, 0));
    final items = [_staticCaster(Vector3(0, 1, 0))];
    final cache = PointShadowCache()..retainCapacity = 2;
    _cacheAll(cache, [a], items);
    _cacheAll(cache, [b], items);
    _cacheAll(cache, [c], items);
    // c casts; of the hidden a and b only the more recent b fits.
    expect(cache.entryFor(a), isNull);
    expect(cache.entryFor(b), isNotNull);
    expect(cache.entryFor(c), isNotNull);

    // No light casts: the capacity keeps both.
    cache.pruneToActive(const []);
    expect(cache.entryCount, 2);
  });

  test('a light that stops caching is evicted despite the capacity', () {
    final a = _point(Vector3(0, 3, 0));
    final b = _point(Vector3(4, 3, 0));
    final items = [_staticCaster(Vector3(0, 1, 0))];
    final cache = PointShadowCache()..retainCapacity = 2;
    _cacheAll(cache, [a, b], items);
    a.light.cacheStaticShadows = false;
    _plan(cache, [b], items);
    expect(cache.entryFor(a), isNull);
  });

  test('refreshCount adds up the face refreshes the plans scheduled', () {
    final a = _point(Vector3(0, 3, 0));
    final items = [_staticCaster(Vector3(0, 1, 0))];
    final cache = PointShadowCache();
    expect(cache.refreshCount, 0);
    var scheduled = 0;
    for (var i = 0; i < 5; i++) {
      scheduled += _plan(cache, [a], items).refreshCount;
    }
    expect(scheduled, 1);
    expect(cache.refreshCount, scheduled);
  });

  test('Scene.debugPointShadowCache is null before any point light caches', () {
    expect(Scene().debugPointShadowCache, isNull);
  });

  test('Scene.pointShadowCacheCapacity: a lamp shadow switched off and on '
      'replays its faces on the first frame back', () async {
    await Scene.initializeStaticResources();
    List<int> run(int capacity) {
      final (scene, light) = _litScene(capacity);
      var frame = 0;
      for (; frame < 6; frame++) {
        _shadowDraws(scene, frame);
      }
      light.castsShadow = false;
      _shadowDraws(scene, frame++);
      final held = scene.debugPointShadowCache?.entryCount == 1;
      light.castsShadow = true;
      final back = _shadowDraws(scene, frame++);
      scene.dispose();
      return [if (held) 1 else 0, back];
    }

    expect(Scene().pointShadowCacheCapacity, 0);
    expect(run(kMaxPointShadows), [1, kPointShadowTilesPerLight]);
    final evicted = run(0);
    expect(evicted[0], 0);
    expect(evicted[1], greaterThan(kPointShadowTilesPerLight));
  }, skip: noGpu);
}
