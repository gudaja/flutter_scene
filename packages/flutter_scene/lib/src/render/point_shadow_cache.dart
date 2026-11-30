import 'package:flutter_scene/src/components/point_light_component.dart';
import 'package:flutter_scene/src/gpu/gpu.dart' as gpu;
import 'package:flutter_scene/src/light.dart' show ShadowCasterFaces;
import 'package:flutter_scene/src/render/point_shadow.dart';

/// Disables [PointShadowCache] so parity tests can render the same frame
/// with the point faces drawn fresh every frame.
bool debugDisablePointShadowCache = false;

/// Everything a point light's cached static faces depend on. The camera is
/// deliberately absent: the cube faces see the world from the light, so a
/// moving camera never re-renders them.
typedef PointShadowKey = ({
  int staticSignature,
  double x,
  double y,
  double z,
  double near,
  double far,
  ShadowCasterFaces faces,
  int channelMask,
  int tileResolution,
});

/// The cache key of caster [slot] of [frame] over a static caster set
/// fingerprinted [staticSignature], rendered at [tileResolution].
PointShadowKey pointShadowKeyOf(
  PointShadowFrame frame,
  int slot,
  int staticSignature,
  int tileResolution,
) {
  final caster = frame.casters[slot];
  final p = caster.worldPosition;
  return (
    staticSignature: staticSignature,
    x: p.x,
    y: p.y,
    z: p.z,
    near: caster.light.shadowNear,
    far: caster.light.shadowFar,
    faces: frame.casterFaces,
    channelMask: frame.casterChannelMasks[slot],
    tileResolution: tileResolution,
  );
}

/// One point light's cached static-caster faces: its two atlas tiles
/// ([tileA] holds faces 0-3 as 2x2 quadrants, [tileB] faces 4-5 in one row
/// of half the tile height), rendered with [key].
class PointShadowCacheEntry {
  gpu.Texture? tileA;
  gpu.Texture? tileB;
  PointShadowKey? key;

  /// Whether the tiles hold the static faces for [key].
  bool hasContent = false;
}

/// Cross-frame cache of shadow-casting point lights' static faces (LMP-2,
/// resolves `TODO(point-shadow-cache)`).
///
/// Static casters ([RenderItem.shadowStatic]) render into persistent
/// per-light tiles only when the light's [PointShadowKey] changes (static
/// caster set, light position, range, near plane, caster faces or channels,
/// tile resolution); every frame copies the tiles into the atlas and draws
/// just the dynamic casters on top, as the directional cascades do. Entries
/// of lights that stop casting are dropped at once, so the cache holds no
/// more than the frame's casters (`2.5 * tile^2 * 4` bytes per light, plus
/// one shared refresh depth of one tile).
class PointShadowCache {
  final Map<PointLightComponent, PointShadowCacheEntry> _entries = {};
  int _depthResolution = 0;
  gpu.Texture? _tileDepth;
  gpu.Texture? _tileDepthHalf;

  /// Number of point-face refreshes (one per light re-render), for tests.
  int refreshCount = 0;

  /// The entries alive after the last [plan].
  int get entryCount => _entries.length;

  /// The entry for each of [casters] (parallel list) and, per caster,
  /// whether it must render its static faces this frame. Drops the entries
  /// of lights no longer among [casters] and every tile on a resolution
  /// change.
  List<(PointShadowCacheEntry, bool)> plan(
    List<PointLightComponent> casters,
    List<PointShadowKey> keys,
  ) {
    _entries.removeWhere((light, _) => !casters.contains(light));
    final out = <(PointShadowCacheEntry, bool)>[];
    for (var i = 0; i < casters.length; i++) {
      final entry = _entries.putIfAbsent(casters[i], PointShadowCacheEntry.new);
      final key = keys[i];
      if (entry.key != null &&
          entry.key!.tileResolution != key.tileResolution) {
        entry
          ..tileA = null
          ..tileB = null;
      }
      final refresh = !entry.hasContent || entry.key != key;
      if (refresh) {
        entry
          ..key = key
          ..hasContent = true;
        refreshCount++;
      }
      out.add((entry, refresh));
    }
    return out;
  }

  /// The depth attachments refreshes render with ([half] = the faces 4-5
  /// tile, half the height). Kept for the tiles' lifetime, as backends cache
  /// a framebuffer per color texture; a new resolution replaces both.
  gpu.Texture tileDepth(int resolution, {bool half = false}) {
    if (_depthResolution != resolution) {
      _depthResolution = resolution;
      _tileDepth = null;
      _tileDepthHalf = null;
    }
    gpu.Texture make(int height) => gpu.gpuContext.createTexture(
      gpu.StorageMode.deviceTransient,
      resolution,
      height,
      format: gpu.gpuContext.defaultDepthStencilFormat,
      enableRenderTargetUsage: true,
      enableShaderReadUsage: false,
    );
    return half
        ? (_tileDepthHalf ??= make(resolution ~/ 2))
        : (_tileDepth ??= make(resolution));
  }

  /// Bytes of the persistent color tiles held now (the depth is transient).
  int get colorBytes {
    var bytes = 0;
    for (final entry in _entries.values) {
      final r = entry.key?.tileResolution ?? 0;
      if (entry.tileA != null) bytes += r * r * 4;
      if (entry.tileB != null) bytes += r * (r ~/ 2) * 4;
    }
    return bytes;
  }
}
