// ignore_for_file: implementation_imports
@TestOn('vm')
library;

import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene_core/src/gpu/raster_sync.dart';
import 'package:scene_world_3d/src/render/frame_transients.dart';

import '../support/gpu_available.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test(
    'the first pass reads its staged vertices across a buffer split',
    () async {
      await Scene.initializeStaticResources();
      final context = gpu.gpuContext;
      final source = Material.getWhitePlaceholderTexture();
      final first = context.createTexture(gpu.StorageMode.devicePrivate, 4, 4);
      final second = context.createTexture(gpu.StorageMode.devicePrivate, 4, 4);
      final fragment = baseShaderLibrary['CopyFragment']!;
      final pipeline = context.createRenderPipeline(
        baseShaderLibrary['FullscreenVertex']!,
        fragment,
      );
      final commands = context.createCommandBuffer();
      final vertices = Float32List.fromList([-1, -1, 3, -1, -1, 3]);
      void copy(gpu.Texture from, gpu.Texture to) {
        final pass = commands.createRenderPass(
          gpu.RenderTarget.singleColor(gpu.ColorAttachment(texture: to)),
        );
        pass.bindPipeline(pipeline);
        pass.setCullMode(gpu.CullMode.none);
        pass.setColorBlendEnable(false);
        pass.bindVertexBuffer(instanceTransients.emplaceTyped(vertices));
        pass.bindTexture(fragment.getUniformSlot('source_texture'), from);
        pass.draw(3);
      }

      final before = rendererSubmissions.latestSubmission;
      copy(source, first);
      copy(first, second);
      // On older engines the second pass has already submitted the first.
      // Let it consume its vertices before the logical submit can upload them.
      await awaitRasterThread();
      expect(rendererSubmissions.latestSubmission, before);
      rendererSubmissions.submit(commands);
      final image = second.asImage();
      try {
        final pixels = (await image.toByteData(
          format: ui.ImageByteFormat.rawRgba,
        ))!;
        expect(pixels.getUint32(0), 0xffffffff);
      } finally {
        image.dispose();
      }
    },
    skip: gpuAvailable()
        ? false
        : 'needs --enable-impeller --enable-flutter-gpu',
  );

  group('a batched split', () {
    var uploads = 0;
    var counting = false;
    rendererSubmissions.addBeforeUploadListener(() {
      if (counting) uploads++;
    });

    late gpu.CommandBuffer commands;
    late gpu.Texture second;

    // Records two copies, the second reading what the first drew, so the
    // engines before 3.53 split the buffer between them.
    Future<void> recordTwoCopies() async {
      await Scene.initializeStaticResources();
      final context = gpu.gpuContext;
      final source = Material.getWhitePlaceholderTexture();
      final first = context.createTexture(gpu.StorageMode.devicePrivate, 4, 4);
      second = context.createTexture(gpu.StorageMode.devicePrivate, 4, 4);
      final fragment = baseShaderLibrary['CopyFragment']!;
      final pipeline = context.createRenderPipeline(
        baseShaderLibrary['FullscreenVertex']!,
        fragment,
      );
      commands = context.createCommandBuffer();
      final vertices = Float32List.fromList([-1, -1, 3, -1, -1, 3]);
      void copy(gpu.Texture from, gpu.Texture to) {
        final pass = commands.createRenderPass(
          gpu.RenderTarget.singleColor(gpu.ColorAttachment(texture: to)),
        );
        pass.bindPipeline(pipeline);
        pass.setCullMode(gpu.CullMode.none);
        pass.setColorBlendEnable(false);
        pass.bindVertexBuffer(instanceTransients.emplaceTyped(vertices));
        pass.bindTexture(fragment.getUniformSlot('source_texture'), from);
        pass.draw(3);
      }

      copy(source, first);
      copy(first, second);
      await awaitRasterThread();
    }

    Future<void> expectWhite(gpu.Texture texture) async {
      final image = texture.asImage();
      try {
        final pixels = (await image.toByteData(
          format: ui.ImageByteFormat.rawRgba,
        ))!;
        expect(pixels.getUint32(0), 0xffffffff);
      } finally {
        image.dispose();
      }
    }

    setUp(() {
      uploads = 0;
      counting = true;
      gpu.commandBufferSplitSubmit = gpu.CommandBufferSplitSubmit.batched;
    });
    tearDown(() {
      counting = false;
      gpu.commandBufferSplitSubmit = gpu.CommandBufferSplitSubmit.eager;
    });

    test(
      'holds every pass until the logical submit',
      () async {
        final before = rendererSubmissions.latestSubmission;
        await recordTwoCopies();
        expect(uploads, 0);
        expect(rendererSubmissions.latestSubmission, before);
        rendererSubmissions.submit(commands);
        await expectWhite(second);
      },
      skip: gpuAvailable()
          ? false
          : 'needs --enable-impeller --enable-flutter-gpu',
    );

    test(
      'uploads staged vertices once, before the first pass',
      () async {
        await recordTwoCopies();
        expect(uploads, 0);
        // Submitted past the tracker, only the split upload reaches the
        // device before the first pass reads its vertices.
        commands.submit();
        expect(uploads, 1);
        await expectWhite(second);
      },
      skip: gpuAvailable()
          ? false
          : 'needs --enable-impeller --enable-flutter-gpu',
    );
  });
}
