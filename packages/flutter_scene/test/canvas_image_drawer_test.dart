// Covers the canvas image drawer hook: a scene starts with the stock composite
// (no drawer), a drawer installed on one scene is not seen by another, and
// null removes it. GPU-gated like the other suites; constructing a Scene reads
// backend capabilities.

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';

import 'support/gpu_available.dart';

void main() {
  if (!gpuAvailable()) {
    test(
      'canvas image drawer suite (skipped: no GPU device)',
      () {},
      skip: 'Requires a GPU device.',
    );
    return;
  }

  bool decline(canvas, image, source, destination, quality) => false;

  test('a scene has no drawer by default', () {
    expect(Scene().canvasImageDrawer, isNull);
  });

  test('the drawer is per scene and null removes it', () {
    final a = Scene();
    final b = Scene();
    a.canvasImageDrawer = decline;
    expect(a.canvasImageDrawer, same(decline));
    expect(b.canvasImageDrawer, isNull);
    a.canvasImageDrawer = null;
    expect(a.canvasImageDrawer, isNull);
  });
}
