'use strict';

const byId = id => document.getElementById(id);
const atlas = byId('atlas');
const gallery = byId('galleryMovie');
const divider = byId('divider');
let comparisonPoster = null;

function drawComparison() {
  const decoded = atlas.readyState >= 2 && !atlas.seeking;
  if (!decoded && !comparisonPoster) return;
  const w = 768, h = 448;
  const split = Math.round(w * Number(divider.value) / 100);
  const reference = byId('ground').getContext('2d');
  const output = byId('prediction').getContext('2d');
  function panel(context, index, left, width) {
    if (!width) return;
    const source = decoded ? atlas : comparisonPoster[index];
    context.drawImage(source, left, decoded ? h * index : 0, width, h, left, 0, width, h);
  }
  panel(reference, 0, 0, w);
  panel(output, 1, 0, split);
  panel(output, 2, split, w - split);
}

divider.oninput = () => {
  divider.parentElement.style.setProperty('--split', divider.value + '%');
  divider.setAttribute('aria-valuetext', divider.value + '% RGB-only baseline');
  drawComparison();
};

function drawGallery(source = gallery) {
  const width = source.videoWidth || source.naturalWidth;
  const height = source.videoHeight || source.naturalHeight;
  if (!width || !height) return;
  for (let index = 0; index < 3; index++) {
    const canvas = byId('view' + index);
    if (canvas.height !== height) canvas.height = height;
    canvas.getContext('2d').drawImage(source, index * width / 3, 0, width / 3, height, 0, 0, canvas.width, height);
  }
}

function loadImage(url) {
  const image = new Image();
  image.src = url;
  return image.decode().then(() => image);
}

function bindPlayer(movie, play, time, clock, status, draw) {
  let animation = 0;
  function show(frame) {
    time.value = frame;
    clock.value = (frame / 12).toFixed(2) + ' s';
  }
  function update() {
    if (movie.readyState >= 2 && !movie.seeking) {
      draw();
      show(Math.min(56, Math.floor(movie.currentTime * 12 + 0.00001)));
    }
  }
  function tick() {
    update();
    if (!movie.paused) animation = requestAnimationFrame(tick);
  }
  movie.addEventListener('play', () => {
    play.textContent = 'Pause';
    cancelAnimationFrame(animation);
    tick();
  });
  movie.addEventListener('pause', () => {
    cancelAnimationFrame(animation);
    play.textContent = 'Play';
    update();
  });
  movie.addEventListener('loadedmetadata', () => { movie.currentTime = 3; });
  movie.addEventListener('seeked', update);
  movie.addEventListener('error', () => { status.textContent = 'Video unavailable. Reload the page to try again.'; });
  play.onclick = async () => {
    if (!movie.paused) { movie.pause(); return; }
    if (movie.ended || movie.currentTime >= 56 / 12) movie.currentTime = 0;
    try { await movie.play(); } catch { status.textContent = 'Playback unavailable. Try reloading the clip.'; }
  };
  time.oninput = () => {
    if (!movie.readyState) return;
    const frame = Number(time.value);
    movie.pause();
    movie.currentTime = (frame + 0.1) / 12;
    show(frame);
  };
  movie.loop = true;
  return url => {
    movie.pause();
    status.textContent = '';
    movie.src = url;
    movie.load();
    show(36);
  };
}

const selectComparison = bindPlayer(atlas, byId('play'), byId('time'), byId('clock'), byId('status'), drawComparison);
const selectGallery = bindPlayer(gallery, byId('galPlay'), byId('galTime'), byId('galClock'), byId('galStatus'), () => drawGallery());

async function changeComparison() {
  const stem = byId('scene').value;
  const base = 'media/compare/' + stem;
  comparisonPoster = null;
  selectComparison(base + (atlas.canPlayType('video/webm; codecs="vp9"') ? '.webm' : '.mp4'));
  const images = await Promise.all(['gt','baseline','joli'].map(name => loadImage(base + '-' + name + '.webp')));
  if (stem === byId('scene').value) { comparisonPoster = images; drawComparison(); }
}

async function changeGallery() {
  const id = byId('galleryPick').value;
  const base = 'media/gallery/triple' + id;
  selectGallery(base + (gallery.canPlayType('video/mp4; codecs="avc1.42E01E"') ? '.mp4' : '.webm'));
  const poster = await loadImage(base + '.webp');
  if (id === byId('galleryPick').value && gallery.readyState < 2) drawGallery(poster);
}
byId('scene').onchange = changeComparison;
byId('galleryPick').onchange = changeGallery;
changeComparison();
changeGallery();
