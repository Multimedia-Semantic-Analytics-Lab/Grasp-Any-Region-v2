/* Prepared masks: hovering and selecting never invoke SAM. */
const preparedMasks = {items: [], hits: null, hover: -1, ready: false, cache: new Map()};
function resetPreparedMasks() {
  preparedMasks.items = []; preparedMasks.hits = null;
  preparedMasks.hover = -1; preparedMasks.ready = false;
}
async function prepareImageMasks() {
  const key = state.imageData;
  let sources = preparedMasks.cache.get(key);
  if (!sources) {
    sources = (await requestJSON('/api/segments/prepare', {image: key})).masks;
    if (preparedMasks.cache.size >= 8) preparedMasks.cache.delete(preparedMasks.cache.keys().next().value);
    preparedMasks.cache.set(key, sources);
  }
  const originals = state.example?.masks || [];
  const items = [], c = freshMask(), context = c.getContext('2d', {willReadFrequently: true});
  for (const src of new Set([...originals, ...sources])) {
    const image = await readImage(src);
    if (image.width !== canvas.width || image.height !== canvas.height) continue;
    context.clearRect(0, 0, c.width, c.height); context.drawImage(image, 0, 0);
    const pixels = context.getImageData(0, 0, c.width, c.height);
    let area = 0, x1 = c.width, y1 = c.height, x2 = -1, y2 = -1;
    for (let i = 0; i < c.width * c.height; i++) {
      const on = pixels.data[i * 4] > 127 && pixels.data[i * 4 + 3] > 0;
      if (on) {
        const x = i % c.width, y = Math.floor(i / c.width);
        area++; x1 = Math.min(x1, x); x2 = Math.max(x2, x); y1 = Math.min(y1, y); y2 = Math.max(y2, y);
      }
      pixels.data[i * 4] = pixels.data[i * 4 + 1] = pixels.data[i * 4 + 2] = on ? 255 : 0;
      pixels.data[i * 4 + 3] = 255;
    }
    if (x2 - x1 < 1 || y2 - y1 < 1) continue;
    context.putImageData(pixels, 0, 0);
    const mask = c.toDataURL('image/png');
    if (items.some(item => item.mask === mask)) continue;
    items.push({area, box: [x1, y1, x2 + 1, y2 + 1], mask, maskImage: image});
  }
  items.sort((a, b) => a.area - b.area);
  const hits = new Uint16Array(canvas.width * canvas.height);
  // Smaller containing masks take priority over large background/whole-object masks.
  for (let index = items.length - 1; index >= 0; index--) {
    context.clearRect(0, 0, c.width, c.height); context.drawImage(items[index].maskImage, 0, 0);
    const pixels = context.getImageData(0, 0, c.width, c.height).data;
    for (let i = 0; i < hits.length; i++) if (pixels[i * 4] > 127 && pixels[i * 4 + 3] > 0) hits[i] = index + 1;
  }
  preparedMasks.items = items; preparedMasks.hits = hits; preparedMasks.ready = true;
  preparedMasks.hover = -1;
}
function preparedMaskAt(p) {
  if (!preparedMasks.ready || p.x < 0 || p.y < 0 || p.x >= canvas.width || p.y >= canvas.height) return -1;
  return preparedMasks.hits[Math.floor(p.y) * canvas.width + Math.floor(p.x)] - 1;
}
function hoverPreparedMask(p) {
  const next = p ? preparedMaskAt(p) : -1;
  if (next === preparedMasks.hover) return;
  preparedMasks.hover = next; draw();
}
function drawPreparedMask() {
  if (state.tool !== 'point' || state.busy || preparedMasks.hover < 0) return;
  const item = preparedMasks.items[preparedMasks.hover];
  const selected = state.regions.findIndex(region => region.mask === item.mask);
  const color = COLORS[selected >= 0 ? selected : state.regions.length % COLORS.length];
  if (item.color !== color) {item.overlay = maskOverlay(item.maskImage, color); item.color = color;}
  ctx.drawImage(item.overlay, 0, 0);
}
function selectPreparedMask(p) {
  const index = preparedMaskAt(p);
  if (index < 0) {showError('No prepared region here. Move over an object or use Box.'); return;}
  const item = preparedMasks.items[index];
  if (state.regions.some(region => region.mask === item.mask)) return;
  addRegion({box: [...item.box], mask: item.mask, maskImage: item.maskImage,
    overlay: maskOverlay(item.maskImage, COLORS[state.regions.length])});
}
