/*
 * Forcly AI — Real-ESRGAN General x4v3 browser engine
 * Output options: 2x (AI x4 inference then high-quality downsample) and 4x.
 * API: window.ForclyAIEngine.upscale(file, { scale: 2|4, onProgress })
 * Returns: { blob, width, height, originalWidth, originalHeight, scale, resizedInput }
 *
 * Practical limits are enforced to reduce browser crashes. Processing occurs locally
 * in the browser after model/runtime downloads; very large images may need a desktop.
 */
(function (global) {
  'use strict';

  const MODEL_URL = 'https://huggingface.co/skillsafe-ai/realesr-general-x4v3/resolve/main/model.onnx';
  const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/ort.min.js';
  const MAX_OUTPUT_MP = 40;
  const MAX_OUTPUT_EDGE = 8192;
  const MAX_INPUT_BYTES = 30 * 1024 * 1024;
  const TILE = 192;
  const OVERLAP = 16;
  const MODEL_SCALE = 4;
  let runtimePromise = null;
  let sessionPromise = null;

  function report(cb, percent, message) {
    if (typeof cb === 'function') {
      try { cb({ percent: Math.max(0, Math.min(100, Math.round(percent))), message }); } catch (_) {}
    }
  }

  function loadRuntime() {
    if (global.ort) return Promise.resolve(global.ort);
    if (!runtimePromise) {
      runtimePromise = new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = ORT_URL;
        script.async = true;
        script.crossOrigin = 'anonymous';
        script.onload = () => global.ort
          ? resolve(global.ort)
          : reject(new Error('ONNX Runtime script loaded but runtime is unavailable.'));
        script.onerror = () => reject(new Error('ONNX Runtime download failed. Check your internet connection.'));
        document.head.appendChild(script);
      }).catch(error => {
        runtimePromise = null;
        throw error;
      });
    }
    return runtimePromise;
  }

  async function loadSession() {
    if (!sessionPromise) {
      sessionPromise = (async () => {
        const ort = await loadRuntime();
        if (ort.env && ort.env.wasm) {
          ort.env.wasm.numThreads = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
          ort.env.wasm.simd = true;
        }
        try {
          return await ort.InferenceSession.create(MODEL_URL, {
            executionProviders: ['webgpu', 'wasm'],
            graphOptimizationLevel: 'all'
          });
        } catch (webgpuError) {
          return await ort.InferenceSession.create(MODEL_URL, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all'
          });
        }
      })().catch(error => {
        sessionPromise = null;
        throw new Error('AI model could not be loaded: ' + (error.message || String(error)));
      });
    }
    return sessionPromise;
  }

  function openImage(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const image = new Image();
      image.onload = () => { URL.revokeObjectURL(url); resolve(image); };
      image.onerror = () => { URL.revokeObjectURL(url); reject(new Error('Selected image is invalid or unsupported.')); };
      image.src = url;
    });
  }

  function makeCanvas(width, height, readFrequently) {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d', readFrequently ? { willReadFrequently: true } : {});
    if (!context) throw new Error('Canvas could not be created. Try a smaller image or another browser.');
    return { canvas, context };
  }

  function toNchw(imageData) {
    const rgba = imageData.data;
    const plane = imageData.width * imageData.height;
    const tensorData = new Float32Array(plane * 3);
    for (let i = 0; i < plane; i++) {
      const p = i * 4;
      tensorData[i] = rgba[p] / 255;
      tensorData[plane + i] = rgba[p + 1] / 255;
      tensorData[plane * 2 + i] = rgba[p + 2] / 255;
    }
    return tensorData;
  }

  function getOutput(session, result) {
    const outputName = session.outputNames && session.outputNames[0];
    return (outputName && result[outputName]) || result[Object.keys(result)[0]];
  }

  function tensorToImageData(tensor) {
    const dims = tensor.dims;
    if (!dims || dims.length < 3) throw new Error('AI model returned an unexpected tensor shape.');
    // Real-ESRGAN x4v3 commonly returns NCHW [1,3,H,W].
    let channels, width, height, layout;
    if (dims.length === 4 && dims[1] >= 3 && dims[1] <= 4) {
      channels = dims[1]; height = dims[2]; width = dims[3]; layout = 'nchw';
    } else if (dims.length === 4 && dims[3] >= 3 && dims[3] <= 4) {
      height = dims[1]; width = dims[2]; channels = dims[3]; layout = 'nhwc';
    } else if (dims.length === 3 && dims[0] >= 3 && dims[0] <= 4) {
      channels = dims[0]; height = dims[1]; width = dims[2]; layout = 'chw';
    } else {
      throw new Error('AI output channels/layout are not supported.');
    }
    const data = tensor.data;
    const output = new ImageData(width, height);
    const plane = width * height;
    for (let i = 0; i < plane; i++) {
      let r, g, b;
      if (layout === 'nchw' || layout === 'chw') {
        r = data[i]; g = data[plane + i]; b = data[plane * 2 + i];
      } else {
        const p = i * channels;
        r = data[p]; g = data[p + 1]; b = data[p + 2];
      }
      const p = i * 4;
      output.data[p] = Math.round(Math.max(0, Math.min(1, r)) * 255);
      output.data[p + 1] = Math.round(Math.max(0, Math.min(1, g)) * 255);
      output.data[p + 2] = Math.round(Math.max(0, Math.min(1, b)) * 255);
      output.data[p + 3] = 255;
    }
    return output;
  }

  async function inferTile(session, ort, sourceContext, x, y, width, height) {
    const imageData = sourceContext.getImageData(x, y, width, height);
    const inputTensor = new ort.Tensor('float32', toNchw(imageData), [1, 3, height, width]);
    const feeds = {};
    feeds[session.inputNames[0]] = inputTensor;
    const result = await session.run(feeds);
    const outputTensor = getOutput(session, result);
    if (!outputTensor) throw new Error('AI model did not return an output.');
    return tensorToImageData(outputTensor);
  }

  async function upscale(file, options) {
    options = options || {};
    const scale = Number(options.scale) === 2 ? 2 : 4;
    const onProgress = options.onProgress;
    if (!(file instanceof Blob)) throw new Error('Please select an image file first.');
    if (file.size > MAX_INPUT_BYTES) throw new Error('Image file exceeds 30 MB. Please use a smaller file.');
    report(onProgress, 1, 'Opening image');

    const image = await openImage(file);
    const originalWidth = image.naturalWidth;
    const originalHeight = image.naturalHeight;
    if (!originalWidth || !originalHeight) throw new Error('Image dimensions could not be read.');

    // Enforce requested output bounds; preserve aspect ratio when reduction is necessary.
    const maxPixels = MAX_OUTPUT_MP * 1000000;
    const maxInputPixels = Math.floor(maxPixels / (scale * scale));
    const ratio = Math.min(
      1,
      Math.sqrt(maxInputPixels / (originalWidth * originalHeight)),
      MAX_OUTPUT_EDGE / (originalWidth * scale),
      MAX_OUTPUT_EDGE / (originalHeight * scale)
    );
    const inputWidth = Math.max(1, Math.floor(originalWidth * ratio));
    const inputHeight = Math.max(1, Math.floor(originalHeight * ratio));
    const sourcePair = makeCanvas(inputWidth, inputHeight, true);
    sourcePair.context.imageSmoothingEnabled = true;
    sourcePair.context.imageSmoothingQuality = 'high';
    sourcePair.context.drawImage(image, 0, 0, inputWidth, inputHeight);

    const aiWidth = inputWidth * MODEL_SCALE;
    const aiHeight = inputHeight * MODEL_SCALE;
    // Intermediate canvas is always 4x because the model itself is x4.
    const aiPair = makeCanvas(aiWidth, aiHeight, false);
    report(onProgress, 4, 'Loading AI model (first run downloads the model)');

    const ort = await loadRuntime();
    const session = await loadSession();
    const sourceContext = sourcePair.context;
    const tilesX = Math.ceil(inputWidth / TILE);
    const tilesY = Math.ceil(inputHeight / TILE);
    const totalTiles = tilesX * tilesY;
    let completed = 0;

    for (let y = 0; y < inputHeight; y += TILE) {
      for (let x = 0; x < inputWidth; x += TILE) {
        const coreWidth = Math.min(TILE, inputWidth - x);
        const coreHeight = Math.min(TILE, inputHeight - y);
        const sx = Math.max(0, x - OVERLAP);
        const sy = Math.max(0, y - OVERLAP);
        const ex = Math.min(inputWidth, x + coreWidth + OVERLAP);
        const ey = Math.min(inputHeight, y + coreHeight + OVERLAP);
        const tileData = await inferTile(session, ort, sourceContext, sx, sy, ex - sx, ey - sy);
        const tilePair = makeCanvas(tileData.width, tileData.height, false);
        tilePair.context.putImageData(tileData, 0, 0);

        const cropX = (x - sx) * MODEL_SCALE;
        const cropY = (y - sy) * MODEL_SCALE;
        const cropWidth = coreWidth * MODEL_SCALE;
        const cropHeight = coreHeight * MODEL_SCALE;
        aiPair.context.drawImage(
          tilePair.canvas,
          cropX, cropY, cropWidth, cropHeight,
          x * MODEL_SCALE, y * MODEL_SCALE, cropWidth, cropHeight
        );

        tilePair.canvas.width = 1;
        tilePair.canvas.height = 1;
        completed++;
        report(onProgress, 8 + (completed / totalTiles) * 87, 'AI enhancing image: tile ' + completed + '/' + totalTiles);
        await new Promise(resolve => setTimeout(resolve, 0));
      }
    }

    let outputCanvas = aiPair.canvas;
    if (scale === 2) {
      const halfPair = makeCanvas(inputWidth * 2, inputHeight * 2, false);
      halfPair.context.imageSmoothingEnabled = true;
      halfPair.context.imageSmoothingQuality = 'high';
      halfPair.context.drawImage(aiPair.canvas, 0, 0, halfPair.canvas.width, halfPair.canvas.height);
      outputCanvas = halfPair.canvas;
      aiPair.canvas.width = 1;
      aiPair.canvas.height = 1;
    }

    report(onProgress, 97, 'Preparing PNG');
    const blob = await new Promise((resolve, reject) => {
      outputCanvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Could not encode output PNG.')), 'image/png');
    });
    const width = outputCanvas.width;
    const height = outputCanvas.height;
    report(onProgress, 100, 'Finished');

    // release source and any image/canvas memory not needed for returned Blob
    sourcePair.canvas.width = 1;
    sourcePair.canvas.height = 1;
    return {
      blob, width, height, originalWidth, originalHeight, scale,
      resizedInput: ratio < 0.9999
    };
  }

  function download(result, filename) {
    if (!result || !(result.blob instanceof Blob)) throw new Error('No processed image is available.');
    const url = URL.createObjectURL(result.blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename || 'forcly-ai-enhanced.png';
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }

  function clearModelCache() {
    if (sessionPromise && typeof sessionPromise.then === 'function') {
      sessionPromise.then(session => {
        try { session.release(); } catch (_) {}
      }).catch(() => {});
    }
    sessionPromise = null;
  }

  global.ForclyAIEngine = { upscale, download, clearModelCache };
})(window);
