import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter_scene/scene.dart';
// ignore: implementation_imports
import 'package:scene_core/src/gpu/gpu.dart' as gpu;

/// Whether this run can render scenes.
///
/// False on the web, where the WebGL2 shim exists but `flutter test` serves
/// no built shader bundles, so `Scene.initializeStaticResources` never
/// completes.
bool gpuAvailable() {
  if (kIsWeb) return false;
  try {
    Scene();
    return true;
  } catch (_) {
    return false;
  }
}

/// Whether this run has a GPU context, for tests that create GPU resources
/// but render nothing.
///
/// Unlike [gpuAvailable], this builds no `Scene`. A `Scene` starts loading
/// its static resources, which registers a memory-pressure listener on the
/// widgets binding, so [gpuAvailable] is false when called from `main()`
/// before a test has initialized a binding, even with a working GPU.
///
/// On the web the context exists only after `initializeGpuBackend`, so a web
/// test checks `kIsWeb` itself.
bool gpuContextAvailable() {
  try {
    // Throws without Impeller, or with Flutter GPU disabled.
    gpu.gpuContext;
    return true;
  } catch (_) {
    return false;
  }
}
