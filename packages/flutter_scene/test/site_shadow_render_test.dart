@TestOn('vm')
library;

// Render parity of the home3d shadow additions on the 0.25 atlas (GPU-gated,
// run with --enable-impeller --enable-flutter-gpu):
//   * WR-77 site shadow map: a fixed tile over a world box darkens the ground
//     under a caster like the cascades do, and publishing the cached tile as
//     the atlas (no per-frame composite) is pixel-identical to compositing it.
//   * LMP-2 PointShadowCache: a point light's cached static faces give the
//     same image as faces drawn fresh every frame, and a camera move re-renders
//     none of them.
//   * WR-88b: cached cascades with no dynamic caster compose without an
//     atlas-sized depth attachment and give the same image as with one.

import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_scene/scene.dart';
// ignore: implementation_imports
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:flutter_test/flutter_test.dart';
import 'package:vector_math/vector_math.dart';

import 'support/gpu_available.dart';

const int _w = 96;
const int _h = 64;

Node _cube(Vector3 at, {bool isStatic = true}) =>
    Node(
        mesh: Mesh(
          CuboidGeometry(Vector3(1, 1, 1)),
          PhysicallyBasedMaterial()
            ..baseColorFactor = Vector4(0.8, 0.3, 0.2, 1)
            ..roughnessFactor = 0.6,
        ),
      )
      ..localTransform = Matrix4.translation(at)
      ..shadowStatic = isStatic;

Node _ground({bool isStatic = true}) => Node(
  mesh: Mesh(
    PlaneGeometry(width: 8, depth: 8),
    PhysicallyBasedMaterial()..baseColorFactor = Vector4(0.6, 0.6, 0.6, 1),
  ),
)..shadowStatic = isStatic;

Scene _sunScene({
  bool site = false,
  bool shadows = true,
  bool dynamicCaster = false,
}) {
  final scene = Scene()..antiAliasingMode = AntiAliasingMode.none;
  scene.add(_cube(Vector3(0.3, 0.5, 0)));
  scene.add(_ground());
  if (dynamicCaster) {
    scene.add(_cube(Vector3(-2, 0.5, 0), isStatic: false));
  }
  scene.directionalLight = DirectionalLight(
    direction: Vector3(-0.5, -1, -0.3),
    castsShadow: shadows,
    shadowMapResolution: 512,
  );
  if (site) {
    scene.directionalLight!.shadowSiteBounds = Aabb3.minMax(
      Vector3(-5, -0.5, -5),
      Vector3(5, 3, 5),
    );
  }
  return scene;
}

Scene _lampScene({bool cacheStaticShadows = true}) {
  final scene = Scene()..antiAliasingMode = AntiAliasingMode.none;
  scene.add(_cube(Vector3(0.0, 0.5, 0)));
  scene.add(_ground());
  scene.add(
    Node()
      ..localTransform = Matrix4.translation(Vector3(1.2, 2.2, 0.8))
      ..addComponent(
        PointLightComponent(
          PointLight(
            range: 8.0,
            intensity: 40.0,
            castsShadow: true,
            shadowMapResolution: 128,
            cacheStaticShadows: cacheStaticShadows,
          ),
        ),
      ),
  );
  return scene;
}

PerspectiveCamera _camera([double x = 0]) => PerspectiveCamera(
  position: Vector3(x, 4.0, 3.0),
  target: Vector3(x, 0.0, 0),
  fovNear: 0.1,
  fovFar: 50,
);

gpu.Texture _target() => gpu.gpuContext.createTexture(
  gpu.StorageMode.devicePrivate,
  _w,
  _h,
  enableRenderTargetUsage: true,
  enableShaderReadUsage: true,
);

/// Renders one frame of [scene] into an external texture and reads it back
/// (the canvas route is not used: rasterizing a Flutter GPU picture crashes
/// the headless software rasterizer, upstream master included).
Future<Uint8List> _pixels(Scene scene, PerspectiveCamera camera) async {
  final texture = _target();
  final frame = scene.renderViewsToTargets([
    RenderViewGroup([
      RenderView(
        camera: camera,
        externalTarget: ExternalRenderTarget.texture(texture),
      ),
    ]),
  ]);
  expect(frame.skipped, isFalse);
  await frame.whenGpuDone;
  final image = texture.asImage();
  final bytes = (await image.toByteData(format: ui.ImageByteFormat.rawRgba))!;
  image.dispose();
  return bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes);
}

/// Sum of the red, green and blue channels.
int _luma(Uint8List p) {
  var sum = 0;
  for (var i = 0; i < p.length; i += 4) {
    sum += p[i] + p[i + 1] + p[i + 2];
  }
  return sum;
}

/// Share of pixels whose worst channel differs by more than [threshold].
double _diffFraction(Uint8List a, Uint8List b, {int threshold = 8}) {
  expect(a.length, b.length);
  var differing = 0;
  for (var i = 0; i < a.length; i += 4) {
    var worst = 0;
    for (var c = 0; c < 3; c++) {
      final d = (a[i + c] - b[i + c]).abs();
      if (d > worst) worst = d;
    }
    if (worst > threshold) differing++;
  }
  return differing / (a.length / 4);
}

Future<Uint8List> _settled(Scene scene, PerspectiveCamera camera) async {
  // The shadow caches fill on the first frames (pipelines may build lazily),
  // and a published site tile reads differently for its first few frames, so
  // the image is taken in the steady state. There, publishing equals
  // compositing only while the Impeller backend submits the command buffers
  // it splits per pass together at submit: submitting each as the next pass
  // opened lost the published tile's shadow after a few frames.
  for (var i = 0; i < 8; i++) {
    await _pixels(scene, camera);
  }
  return _pixels(scene, camera);
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final noGpu = gpuAvailable()
      ? null
      : 'Requires a GPU device: --enable-impeller --enable-flutter-gpu.';

  setUpAll(() async {
    if (noGpu != null) return;
    await Scene.initializeStaticResources();
    await Scene.preload();
  });

  tearDown(() {
    debugDisableSiteShadowTilePublish = false;
    debugAlwaysAllocateShadowAtlas = false;
  });

  group('site shadow (WR-77)', () {
    test('the site map shadows the ground like the cascades', () async {
      final camera = _camera();
      final lit = await _settled(_sunScene(shadows: false), camera);
      final cascades = await _settled(_sunScene(), camera);
      final site = await _settled(_sunScene(site: true), camera);
      // The cube's shadow darkens the ground in both, by about the same.
      expect(_luma(cascades), lessThan(_luma(lit)));
      expect(_luma(site), lessThan(_luma(lit)));
      expect(
        (_luma(site) - _luma(cascades)).abs() / _luma(lit),
        lessThan(0.02),
      );
      expect(_diffFraction(site, cascades, threshold: 40), lessThan(0.05));
    }, skip: noGpu);

    test('publishing the cached tile equals compositing it', () async {
      final camera = _camera();
      final published = await _settled(_sunScene(site: true), camera);
      debugDisableSiteShadowTilePublish = true;
      final composed = await _settled(_sunScene(site: true), camera);
      expect(_diffFraction(published, composed), lessThan(0.002));
    }, skip: noGpu);

    test('a dynamic caster still shadows under the site map', () async {
      final camera = _camera();
      final still = await _settled(_sunScene(site: true), camera);
      final withDynamic = await _settled(
        _sunScene(site: true, dynamicCaster: true),
        camera,
      );
      expect(_luma(withDynamic), lessThan(_luma(still)));
    }, skip: noGpu);
  });

  group('cached cascades without a dynamic caster (WR-88b)', () {
    test('compose the same with and without an atlas depth', () async {
      final camera = _camera();
      final noDepth = await _settled(_sunScene(), camera);
      debugAlwaysAllocateShadowAtlas = true;
      final always = await _settled(_sunScene(), camera);
      expect(_diffFraction(noDepth, always), lessThan(0.002));
    }, skip: noGpu);
  });

  // The cache itself (camera moves, refresh keys) is covered by
  // render/point_shadow_cache_test.dart; this pins its replay into an atlas
  // that skips the depth attachment (WR-88b).
  group('point shadow cache over the depth-free atlas', () {
    test('cached static faces give the image of fresh faces', () async {
      final camera = _camera();
      final cached = await _settled(_lampScene(), camera);
      final fresh = await _settled(
        _lampScene(cacheStaticShadows: false),
        camera,
      );
      expect(_diffFraction(cached, fresh), lessThan(0.002));
    }, skip: noGpu);
  });
}
