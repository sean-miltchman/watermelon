// Pure forest evaluation, also exercised against the Python model during export.
export function forestPrediction(features, forest) {
  if (features.length !== forest.featureCount) throw new Error('Unexpected image features.');
  let total = 0;
  for (const tree of forest.trees) {
    let node = 0;
    while (tree.left[node] !== -1) {
      const value = features[tree.feature[node]];
      if (!Number.isFinite(value)) throw new Error('Invalid image features.');
      node = value <= tree.threshold[node] ? tree.left[node] : tree.right[node];
    }
    total += tree.value[node];
  }
  const average = total / forest.trees.length;
  if (!Number.isFinite(average)) throw new Error('Invalid model output.');
  return Math.floor(Math.min(10, Math.max(1, average)) + 0.5);
}

export function imageTensor(image, preprocessing) {
  const { resizeShortSide, cropSize, mean, std } = preprocessing;
  const width = image.naturalWidth;
  const height = image.naturalHeight;
  // Match torchvision's aspect-preserving short-side resize and center crop.
  // Safari's high-quality canvas resampling can differ slightly from Pillow.
  const scale = resizeShortSide / Math.min(width, height);
  const resizedWidth = Math.floor(width * scale);
  const resizedHeight = Math.floor(height * scale);
  const resized = document.createElement('canvas');
  resized.width = resizedWidth;
  resized.height = resizedHeight;
  const resizeContext = resized.getContext('2d');
  resizeContext.fillStyle = '#000';
  resizeContext.fillRect(0, 0, resizedWidth, resizedHeight);
  resizeContext.imageSmoothingEnabled = true;
  resizeContext.imageSmoothingQuality = 'high';
  resizeContext.drawImage(image, 0, 0, resizedWidth, resizedHeight);
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = cropSize;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  // Python round() uses ties-to-even for the center-crop offset.
  const halfEven = (value) => value % 1 === 0.5 ? 2 * Math.round(value / 2) : Math.round(value);
  context.drawImage(resized, halfEven((resizedWidth - cropSize) / 2), halfEven((resizedHeight - cropSize) / 2), cropSize, cropSize, 0, 0, cropSize, cropSize);
  const pixels = context.getImageData(0, 0, cropSize, cropSize).data;
  const plane = cropSize * cropSize;
  const tensor = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let channel = 0; channel < 3; channel++) tensor[channel * plane + i] = (pixels[4 * i + channel] / 255 - mean[channel]) / std[channel];
  }
  return tensor;
}
