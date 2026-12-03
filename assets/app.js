import { forestPrediction, imageTensor } from './inference.js';

const $ = (selector) => document.querySelector(selector);
const camera = $('#camera-input');
const upload = $('#upload-input');
const predict = $('#predict-button');
const status = $('#status');
const error = $('#error');
let selectedPhoto;
let previewURL;
let busy = false;
let runtimePromise;

function showError(message) {
  error.textContent = message;
  error.hidden = false;
}

function clearPhoto() {
  if (busy) return;
  selectedPhoto = undefined;
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = undefined;
  camera.value = '';
  upload.value = '';
  $('#preview').removeAttribute('src');
  for (const selector of ['#preview', '#photo-tag', '#photo-details', '#predict-button', '#result', '#error', '#status']) $(selector).hidden = true;
  $('#placeholder').hidden = false;
  $('#file-hint').hidden = false;
}

async function choosePhoto(file) {
  if (busy || !file) return;
  clearPhoto();
  if (file.size > 10 * 1024 * 1024) return showError('Choose a photo under 10 MB.');
  if (!file.type.startsWith('image/')) return showError('Choose an image file, such as a JPG, PNG, or WebP.');
  const url = URL.createObjectURL(file);
  previewURL = url;
  const image = $('#preview');
  image.src = url;
  try {
    await image.decode();
    if (url !== previewURL) return;
    if (image.naturalWidth * image.naturalHeight > 25_000_000) throw new Error('Choose a photo smaller than 25 megapixels.');
    if (Math.max(image.naturalWidth, image.naturalHeight) / Math.min(image.naturalWidth, image.naturalHeight) > 12) throw new Error('Crop the photo closer to the melon, then try again.');
    selectedPhoto = file;
    $('#filename').textContent = file.name;
    for (const selector of ['#preview', '#photo-tag', '#photo-details', '#predict-button']) $(selector).hidden = false;
    $('#placeholder').hidden = true;
    $('#file-hint').hidden = true;
  } catch (failure) {
    if (url !== previewURL) return;
    clearPhoto();
    showError(/megapixels|Crop the photo/.test(failure.message) ? failure.message : 'Safari couldn’t open this photo. Try a JPG, PNG, or WebP.');
  }
}

$('#take-photo').addEventListener('click', () => camera.click());
$('#upload-photo').addEventListener('click', () => upload.click());
for (const input of [camera, upload]) input.addEventListener('change', () => choosePhoto(input.files[0]));
$('#remove-photo').addEventListener('click', clearPhoto);
$('#try-again').addEventListener('click', () => { clearPhoto(); $('#take-photo').focus(); });
const zone = $('#photo-zone');
zone.addEventListener('dragover', (event) => { event.preventDefault(); if (!busy) zone.classList.add('dragging'); });
zone.addEventListener('dragleave', () => zone.classList.remove('dragging'));
zone.addEventListener('drop', (event) => { event.preventDefault(); zone.classList.remove('dragging'); choosePhoto(event.dataTransfer.files[0]); });

async function loadRuntime() {
  // Pinned version: keep the JavaScript and WASM files on the same version.
  const ort = await import('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs');
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  ort.env.wasm.numThreads = 1; // GitHub Pages does not provide cross-origin isolation.
  const [session, response] = await Promise.all([
    ort.InferenceSession.create(new URL('./features.onnx', import.meta.url).href, { executionProviders: ['wasm'] }),
    fetch(new URL('./forest.json?v=836502e5b947', import.meta.url)),
  ]);
  if (!response.ok) throw new Error('The model files could not be downloaded. Please try again.');
  const forest = await response.json();
  if (forest.schema !== 1 || !forest.trees?.length) throw new Error('This model version is not supported.');
  return { ort, session, forest };
}

$('#predict-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!selectedPhoto || busy) return;
  busy = true;
  for (const element of [predict, camera, upload, $('#take-photo'), $('#upload-photo'), $('#remove-photo')]) element.disabled = true;
  $('#result').hidden = true;
  error.hidden = true;
  status.hidden = false;
  status.textContent = 'Loading the model on your device… First use may take a moment.';
  predict.textContent = 'Predicting…';
  try {
    runtimePromise ||= loadRuntime().catch((failure) => { runtimePromise = undefined; throw failure; });
    const { ort, session, forest } = await runtimePromise;
    status.textContent = 'Reading your photo locally…';
    const data = imageTensor($('#preview'), forest.preprocessing);
    const tensor = new ort.Tensor('float32', data, [1, 3, 224, 224]);
    let outputs;
    let rating;
    try {
      outputs = await session.run({ image: tensor });
      rating = forestPrediction(outputs.features.data, forest);
    } finally {
      tensor.dispose();
      if (outputs) for (const output of Object.values(outputs)) output.dispose();
    }
    $('#rating').textContent = rating;
    $('#score-fill').style.width = `${rating * 10}%`;
    $('#result').hidden = false;
    $('#result').focus({ preventScroll: true });
    $('#result').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth', block: 'nearest' });
  } catch (failure) {
    console.error('Prediction failed:', failure);
    showError('We couldn’t run the prediction. Check your internet connection and try again. If it keeps happening, try a smaller JPG in an up-to-date browser.');
  } finally {
    busy = false;
    for (const element of [predict, camera, upload, $('#take-photo'), $('#upload-photo'), $('#remove-photo')]) element.disabled = false;
    status.hidden = true;
    predict.textContent = 'Predict rating';
  }
});

const observer = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    const modelVisible = entry.target.id === 'model';
    for (const [selector, active] of [['#model-nav', modelVisible], ['#scan-nav', !modelVisible]]) {
      $(selector).classList.toggle('active', active);
      if (active) $(selector).setAttribute('aria-current', 'location');
      else $(selector).removeAttribute('aria-current');
    }
  }
}, { rootMargin: '-15% 0px -50% 0px' });
observer.observe($('#scan'));
observer.observe($('#model'));
window.addEventListener('pagehide', () => { if (previewURL) URL.revokeObjectURL(previewURL); });
