import 'dart:typed_data' show Uint16List;
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart' show internal;
import 'package:flutter/services.dart';

import '../asset_helpers.dart';
import '../gpu/gpu.dart' as gpu;
import '../render/mip_sampling_probe.dart';
import 'basisu/basis_ktx2_loader.dart'
    show currentCompressionSupport, gpuTextureFromAnyKtx2Async;
import 'encoded_image.dart';
import 'mip_upload_web.dart' if (dart.library.io) 'mip_upload_native.dart';
import 'mipmap.dart';
import 'mipmap_async.dart';

/// Something a material can sample: it yields the GPU texture to sample for the
/// current frame and the sampler to bind it with. Implemented by [Texture2D]
/// (a static image) and `RenderTexture` (a live, rendered-into texture).
///
/// {@category Assets and loading}
abstract interface class TextureSource {
  /// The GPU texture to sample this frame, or null when none is available yet
  /// (a live source before its first frame; callers substitute a placeholder).
  gpu.Texture? get sampledTexture;

  /// The sampler this source is bound with.
  gpu.SamplerOptions get sampledSampler;
}

/// Wraps a raw [gpu.Texture] as a [TextureSource], for advanced or interop
/// cases that already own a GPU texture (widget/particle textures, custom
/// pipelines) and do not need [Texture2D]'s image decode and mip generation.
///
/// {@category Assets and loading}
class GpuTextureSource implements TextureSource {
  GpuTextureSource(this.texture, {gpu.SamplerOptions? sampler})
    : sampler = sampler ?? _defaultSampler(texture);

  // Trilinear and anisotropic when the texture carries a mip chain, matching
  // what [TextureSampling] gives a [Texture2D]. Anisotropy needs linear
  // min/mag/mip filtering, so a mipless texture leaves it off.
  static gpu.SamplerOptions _defaultSampler(gpu.Texture texture) {
    final mipped = texture.mipLevelCount > 1;
    return gpu.SamplerOptions(
      minFilter: gpu.MinMagFilter.linear,
      magFilter: gpu.MinMagFilter.linear,
      mipFilter: mipped ? gpu.MipFilter.linear : gpu.MipFilter.nearest,
      widthAddressMode: gpu.SamplerAddressMode.repeat,
      heightAddressMode: gpu.SamplerAddressMode.repeat,
      maxAnisotropy: mipped ? TextureSampling.defaultMaxAnisotropy : 1,
    );
  }

  final gpu.Texture texture;
  final gpu.SamplerOptions sampler;

  @override
  gpu.Texture? get sampledTexture => texture;

  @override
  gpu.SamplerOptions get sampledSampler => sampler;
}

/// How a texture is sampled. The defaults are trilinear, anisotropic, and
/// mipmapped, the tasteful default for material textures viewed in 3D.
///
/// {@category Assets and loading}
class TextureSampling {
  const TextureSampling({
    this.mipmaps = true,
    this.maxMipmapLevels,
    this.minFilter = gpu.MinMagFilter.linear,
    this.magFilter = gpu.MinMagFilter.linear,
    this.mipFilter = gpu.MipFilter.linear,
    this.maxAnisotropy = defaultMaxAnisotropy,
    this.addressMode = gpu.SamplerAddressMode.repeat,
  });

  /// The anisotropy a mipmapped texture samples with by default, shared with
  /// [GpuTextureSource] so a texture filters the same however it was built.
  static const int defaultMaxAnisotropy = 8;

  /// Whether the texture carries a mip chain (built at creation) and is sampled
  /// with mip filtering. Turn off for UI/full-screen sources never minified.
  final bool mipmaps;

  /// Caps the number of mip levels generated (null builds the full chain).
  /// A texture atlas uses this so tiles stop shrinking before they merge into
  /// their neighbors across the padding gutter.
  final int? maxMipmapLevels;

  final gpu.MinMagFilter minFilter;
  final gpu.MinMagFilter magFilter;
  final gpu.MipFilter mipFilter;

  /// Maximum anisotropy (clamped to the device max). 1 disables it.
  final int maxAnisotropy;

  final gpu.SamplerAddressMode addressMode;

  gpu.SamplerOptions toSamplerOptions() {
    final effectiveMipFilter = mipmaps ? mipFilter : gpu.MipFilter.nearest;
    // Anisotropic filtering requires linear min/mag/mip filtering; pairing it
    // with any nearest filter is rejected, so drop it when a filter is nearest
    // (e.g. a mipmaps-off UI texture).
    final allLinear =
        minFilter == gpu.MinMagFilter.linear &&
        magFilter == gpu.MinMagFilter.linear &&
        effectiveMipFilter == gpu.MipFilter.linear;
    return gpu.SamplerOptions(
      minFilter: minFilter,
      magFilter: magFilter,
      mipFilter: effectiveMipFilter,
      widthAddressMode: addressMode,
      heightAddressMode: addressMode,
      maxAnisotropy: allLinear ? maxAnisotropy : 1,
    );
  }
}

/// A 2D image texture ready to bind to a material's texture slot.
///
/// Create one from an asset ([fromAsset]), a decoded `dart:ui` image
/// ([fromImage]), or raw RGBA pixels ([fromPixels]). A mip chain is generated
/// at creation, downsampled correctly for the texture's [TextureContent] (sRGB
/// color averaged in linear light, normals renormalized), and the texture
/// carries its own [TextureSampling] (trilinear + anisotropic by default).
///
/// ```dart
/// final albedo = await Texture2D.fromAsset('assets/brick_color.png');
/// final normal = await Texture2D.fromAsset('assets/brick_normal.png',
///     content: TextureContent.normal);
/// material.baseColorTexture = albedo;
/// material.normalTexture = normal;
/// ```
/// {@category Assets and loading}
class Texture2D implements TextureSource {
  Texture2D._(this._texture, this._sampler);

  final gpu.Texture _texture;
  final gpu.SamplerOptions _sampler;

  /// The underlying GPU texture, for advanced/interop use.
  gpu.Texture get gpuTexture => _texture;

  @override
  gpu.Texture? get sampledTexture => _texture;

  @override
  gpu.SamplerOptions get sampledSampler => _sampler;

  /// Builds a texture from RGBA8888 [pixels] (straight alpha, row-major) of
  /// [width] x [height].
  static Texture2D fromPixels(
    Uint8List pixels,
    int width,
    int height, {
    TextureContent content = TextureContent.color,
    TextureSampling sampling = const TextureSampling(),
  }) => Texture2D._(
    uploadMipLevels(
      sampling.mipmaps && mipChainsAreSampled
          ? generateMipChain(pixels, width, height, content)
          : <MipLevel>[MipLevel(width, height, pixels)],
      width,
      height,
      maxMipmapLevels: sampling.maxMipmapLevels,
    ),
    sampling.toSamplerOptions(),
  );

  /// Builds a single-level `r16g16b16a16Float` texture from half-float bit
  /// patterns [halfPixels] (RGBA, row-major, 4 halves per texel) of [width] x
  /// [height] — for CPU-generated images that 8-bit storage would band (a
  /// baked sky panorama). The values are sampled as stored (no sRGB decode),
  /// so the caller picks the encoding. There is no mip chain (the generator
  /// is 8-bit); [sampling] only sets filters and wrapping.
  ///
  /// Every backend already uploads `r16g16b16a16Float` from the CPU (the DFG
  /// table, radiance atlases); the format is filterable on Vulkan, Metal,
  /// OpenGL ES 3.0 and WebGL2.
  static Texture2D fromHalfPixels(
    Uint16List halfPixels,
    int width,
    int height, {
    TextureSampling sampling = const TextureSampling(mipmaps: false),
  }) {
    if (halfPixels.length != width * height * 4) {
      throw ArgumentError(
        'Half pixel data must hold ${width * height * 4} halves, '
        'got ${halfPixels.length}.',
      );
    }
    final texture = gpu.gpuContext.createTexture(
      gpu.StorageMode.hostVisible,
      width,
      height,
      format: gpu.PixelFormat.r16g16b16a16Float,
      enableRenderTargetUsage: false,
    );
    texture.overwrite(ByteData.sublistView(halfPixels));
    return Texture2D._(texture, sampling.toSamplerOptions());
  }

  /// This texture's GPU image sampled with [sampler] instead (for example a
  /// glTF sampler's wrap and filter modes). The GPU texture is shared.
  @internal
  Texture2D withSampler(gpu.SamplerOptions sampler) =>
      Texture2D._(_texture, sampler);

  /// Wraps an already-uploaded GPU [texture] with [sampling] (the KTX2 load
  /// paths, whose mip chains come from the file rather than the generator).
  @internal
  static Texture2D fromGpuTexture(
    gpu.Texture texture, {
    TextureSampling sampling = const TextureSampling(),
  }) => Texture2D._(texture, sampling.toSamplerOptions());

  /// Builds a texture from a decoded [image]. The mip chain is built on a
  /// background isolate, so the returned future completes without having
  /// blocked the caller for the downsample.
  ///
  /// Set [opaque] when every pixel of [image] is fully opaque. A texture that
  /// then needs no mip chain wraps the image's own GPU texture instead of
  /// reading it back and uploading it again. The wrapper keeps the image's
  /// storage alive, so [image] may still be disposed. It is opt-in because the
  /// image's texture is premultiplied and the readback is straight alpha, which
  /// only agree where alpha is 1. Backends that cannot wrap the image (the web)
  /// read it back regardless.
  static Future<Texture2D> fromImage(
    ui.Image image, {
    TextureContent content = TextureContent.color,
    TextureSampling sampling = const TextureSampling(),
    bool opaque = false,
  }) async {
    if (opaque && !(sampling.mipmaps && mipChainsAreSampled)) {
      gpu.Texture? wrapped;
      try {
        wrapped = gpu.Texture.fromImage(gpu.gpuContext, image);
      } on Object {
        wrapped = null;
      }
      if (wrapped != null) {
        return Texture2D._(wrapped, sampling.toSamplerOptions());
      }
    }
    final bytes = await image.toByteData(
      format: ui.ImageByteFormat.rawStraightRgba,
    );
    if (bytes == null) {
      throw Exception('Failed to read RGBA data from image.');
    }
    final pixels = bytes.buffer.asUint8List();
    if (!(sampling.mipmaps && mipChainsAreSampled)) {
      return fromPixels(
        pixels,
        image.width,
        image.height,
        content: content,
        sampling: sampling,
      );
    }
    // Build the mip chain on a background isolate so a large image does not
    // block the UI isolate while it downsamples; only the upload below runs
    // here.
    final levels = await generateMipChainAsync(
      pixels,
      image.width,
      image.height,
      content,
    );
    return Texture2D._(
      uploadMipLevels(
        levels,
        image.width,
        image.height,
        maxMipmapLevels: sampling.maxMipmapLevels,
      ),
      sampling.toSamplerOptions(),
    );
  }

  /// Decodes and uploads an encoded image (PNG, JPEG, and whatever else the
  /// platform reads) from [bytes].
  ///
  /// Where the backend decodes for itself (the web, whose browser decodes off
  /// the main thread and whose mip chain is built on the GPU) the pixels never
  /// pass through Dart; elsewhere the platform codec decodes them. [maxSize]
  /// caps the longest side, scaling a larger image down as it decodes, so an
  /// app can bound texture memory without holding the full-size pixels.
  static Future<Texture2D> fromEncodedBytes(
    Uint8List bytes, {
    TextureContent content = TextureContent.color,
    TextureSampling sampling = const TextureSampling(),
    int? maxSize,
  }) async {
    final direct = await gpuTextureFromEncodedBytes(
      bytes,
      content: content,
      mipmaps: sampling.mipmaps,
      maxMipmapLevels: sampling.maxMipmapLevels,
      maxSize: maxSize,
    );
    if (direct != null) return Texture2D._(direct, sampling.toSamplerOptions());
    final image = await decodeEncodedImage(bytes, maxSize: maxSize);
    try {
      // The platform decoder already uploaded the image with a full mip chain
      // built on the GPU (Impeller's decoder generates mipmaps on upload), so
      // wrapping it avoids both the GPU readback and the CPU downsample. The
      // GPU chain averages stored values (not linear light) and the image is
      // premultiplied.
      // JPEG only: it has no alpha, so premultiplied equals straight.
      final isJpeg = bytes.length > 2 && bytes[0] == 0xFF && bytes[1] == 0xD8;
      if (isJpeg && sampling.mipmaps && mipChainsAreSampled) {
        gpu.Texture? wrapped;
        try {
          wrapped = gpu.Texture.fromImage(gpu.gpuContext, image);
        } on Object {
          wrapped = null;
        }
        if (wrapped != null && wrapped.mipLevelCount > 1) {
          return Texture2D._(wrapped, sampling.toSamplerOptions());
        }
      }
      return await fromImage(image, content: content, sampling: sampling);
    } finally {
      image.dispose();
    }
  }

  /// Uploads a standard KTX2 file from [bytes] (Basis Universal UASTC or
  /// ETC1S, or plain RGBA8, as glTF `KHR_texture_basisu` carries, or ASTC 4x4
  /// blocks stored as is): block compressed where the device samples the
  /// payload's family (UASTC to ASTC 4x4, ETC1S to BC or ETC2, stored ASTC
  /// without transcoding), otherwise decoded to rgba8 (stored ASTC then fails:
  /// there is no CPU ASTC decoder). The decode runs off the main isolate and
  /// the file's own mip chain is uploaded. [maxSize]
  /// caps the longest side by skipping the file's larger stored levels (no
  /// resampling; a base-only file loads at its stored size). Throws a
  /// [Ktx2FormatException] when the file cannot be decoded.
  static Future<Texture2D> fromKtx2Bytes(
    Uint8List bytes, {
    TextureContent content = TextureContent.color,
    TextureSampling sampling = const TextureSampling(),
    int? maxSize,
  }) async => Texture2D._(
    await gpuTextureFromAnyKtx2Async(bytes, content: content, maxSize: maxSize),
    sampling.toSamplerOptions(),
  );

  /// The block-compression families the current GPU context samples, by
  /// name (`astc`, `bc`, `etc2`), most preferred first. A UASTC KTX2 file
  /// uploads compressed only with `astc`, ETC1S with `bc` or `etc2`; without
  /// them [fromKtx2Bytes] decodes to rgba8. A stored ASTC 4x4 file needs
  /// `astc`.
  static List<String> get blockCompressionFamilies => [
    for (final family in currentCompressionSupport()) family.name,
  ];

  /// Loads the standard KTX2 asset at [assetPath] and uploads it as
  /// [fromKtx2Bytes] does.
  static Future<Texture2D> fromKtx2Asset(
    String assetPath, {
    TextureContent content = TextureContent.color,
    TextureSampling sampling = const TextureSampling(),
    AssetBundle? bundle,
    int? maxSize,
  }) async => fromKtx2Bytes(
    await bytesFromAsset(assetPath, bundle: bundle),
    content: content,
    sampling: sampling,
    maxSize: maxSize,
  );

  /// Loads, decodes, and uploads the image asset at [assetPath], as
  /// [fromEncodedBytes] does.
  static Future<Texture2D> fromAsset(
    String assetPath, {
    TextureContent content = TextureContent.color,
    TextureSampling sampling = const TextureSampling(),
    AssetBundle? bundle,
    int? maxSize,
  }) async => fromEncodedBytes(
    await bytesFromAsset(assetPath, bundle: bundle),
    content: content,
    sampling: sampling,
    maxSize: maxSize,
  );
}

/// Uploads a prebuilt mip chain ([levels], base first) as a texture of
/// [width] x [height], capping the chain the allocator will accept.
///
/// Shared by the synchronous [Texture2D.fromPixels] and the async paths that
/// build their chain on a background isolate, so both agree on the cap and the
/// per-level upload.
gpu.Texture uploadMipLevels(
  List<MipLevel> levels,
  int width,
  int height, {
  int? maxMipmapLevels,
}) {
  // The GPU allocator caps mip levels at fullMipCount (floor(log2(min(w, h)))),
  // which is below the canonical chain length for non-square textures, so
  // clamp before requesting the texture or creation throws a range error.
  final maxLevels = gpu.Texture.fullMipCount(width, height);
  final cap = maxMipmapLevels;
  final limit = cap != null && cap >= 1 && cap < maxLevels ? cap : maxLevels;
  final capped = limit < levels.length ? levels.sublist(0, limit) : levels;
  final texture = gpu.gpuContext.createTexture(
    gpu.StorageMode.hostVisible,
    width,
    height,
    mipLevelCount: capped.length,
  );
  uploadLevelsInto(texture, capped);
  return texture;
}
