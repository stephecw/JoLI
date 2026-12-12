'use strict';
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
function mediaUrl(video, stem) {
  return stem + (video.canPlayType('video/mp4; codecs="avc1.42E01E"') ? '.mp4' : '.webm');
}
function bindComparison(card) {
  const reference = card.querySelector('.ground video');
  const predictions = [card.querySelector('.baseline video'),card.querySelector('.joint video')];
  const players = [reference, ...predictions];
  let playing = false, pendingPlay = false, animation = 0, sceneGeneration = 0;
  function showTime() {
    const frame = Math.min(56, Math.floor(reference.currentTime * 12 + 0.0001));
    card.querySelector('input[type=range]').value = frame;
    card.querySelector('output').value = (frame / 12).toFixed(2) + ' s';
  }
  function tick() {
    showTime();
    for (const video of predictions) {
      const drift = reference.currentTime - video.currentTime;
      if (video.readyState >= 3 && !video.seeking && Math.abs(drift) > 0.2) {
        video.currentTime = reference.currentTime;
      } else {
        video.playbackRate = Math.abs(drift) < 0.025 ? 1 : Math.max(0.9, Math.min(1.1, 1 + drift));
      }
    }
    if (playing) animation = requestAnimationFrame(tick);
  }
  function pause() {
    pendingPlay = false;
    playing = false;
    cancelAnimationFrame(animation);
    players.forEach(video => video.pause());
    card.querySelector('.play').textContent = 'Play';
  }
  async function play() {
    if (playing || pendingPlay) return;
    const generation = sceneGeneration;
    pendingPlay = true;
    try {
      await Promise.all(players.map(video => video.play()));
      if (generation !== sceneGeneration || !pendingPlay) return;
      playing = true;
      card.querySelector('.play').textContent = 'Pause';
      tick();
    } catch (error) {
      if (generation === sceneGeneration && error.name !== 'AbortError') pause();
    } finally { if (generation === sceneGeneration) pendingPlay = false; }
  }
  function selectScene() {
    sceneGeneration++;
    pause();
    const prefix = 'media/compare/' + card.dataset.scene + '-';
    const tracks = ['recorded','rgb','joint'];
    players.forEach((video,index) => { video.src = mediaUrl(video, prefix + tracks[index]); video.load(); });
    card.querySelector('input[type=range]').value = 0;
    card.querySelector('output').value = '0.00 s';

  }

  card.querySelector('.play').onclick = () => playing || pendingPlay ? pause() : play();
  card.querySelector('input[type=range]').oninput = () => {
    const frame = Number(card.querySelector('input[type=range]').value);
    pause();
    players.forEach(video => { if (video.readyState) video.currentTime = (frame + 0.1) / 12; });
    card.querySelector('output').value = (frame / 12).toFixed(2) + ' s';
  };
  reference.addEventListener('error', () => { card.querySelector('.status').textContent = 'This clip could not be loaded.'; });
  reference.addEventListener('loadeddata', () => { card.querySelector('.status').textContent = ''; });

  const wipe = card.querySelector('.wipe');
  const handle = card.querySelector('.handle');
  function moveSplit(value) {
    const split = Math.max(0, Math.min(100, value));
    wipe.style.setProperty('--split', split + '%');
    handle.setAttribute('aria-valuenow', String(Math.round(split)));
    handle.setAttribute('aria-valuetext', Math.round(split) + '% RGB-only baseline');
  }
  function pointSplit(event) {
    const rect = wipe.getBoundingClientRect();
    moveSplit(100 * (event.clientX - rect.left) / rect.width);
  }
  wipe.onpointerdown = event => {
    if (event.button !== 0) return;
    wipe.setPointerCapture(event.pointerId);
    handle.focus({preventScroll:true});
    pointSplit(event);
  };
  wipe.onpointermove = event => { if (wipe.hasPointerCapture(event.pointerId)) pointSplit(event); };
  handle.onkeydown = event => {
    const value = Number(handle.getAttribute('aria-valuenow'));
    const keys = {ArrowLeft:value-2, ArrowRight:value+2, Home:0, End:100};
    if (event.key in keys) { event.preventDefault(); moveSplit(keys[event.key]); }
  };
  new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) {
      if (!reference.getAttribute('src')) selectScene();
      if (!reduced) play();
    } else pause();
  }, {threshold:0.15}).observe(card);
}
document.querySelectorAll('.scene-card').forEach(bindComparison);
const observer = new IntersectionObserver(entries => {
  for (const entry of entries) {
    const video = entry.target;
    if (entry.isIntersecting) {
      if (video.dataset.src && !video.getAttribute('src')) {
        video.src = mediaUrl(video, video.dataset.src);
        video.load();
      }
      if (!reduced) video.play().catch(() => {});
    } else video.pause();
  }
}, {threshold:0.15});
document.querySelectorAll('video[data-src], #methodMovie').forEach(video => observer.observe(video));

document.querySelectorAll('.requested-paths').forEach(group => {
  const video = group.nextElementSibling;
  const paths = Array.from(group.querySelectorAll('svg'), svg => ({
    points:svg.querySelector('polyline').points, marker:svg.querySelector('circle')
  }));
  function showPosition(seconds) {
    for (const {points,marker} of paths) {
      const index = Math.min(points.numberOfItems - 1, Math.floor(seconds * 12 + 0.0001));
      const point = points.getItem(index);
      marker.setAttribute('cx', point.x);
      marker.setAttribute('cy', point.y);
    }
  }
  let animation = 0;
  function tick() {
    showPosition(video.currentTime);
    if (!video.paused) animation = requestAnimationFrame(tick);
  }
  video.addEventListener('play', () => { cancelAnimationFrame(animation); tick(); });
  for (const event of ['pause','timeupdate','seeking','seeked']) {
    video.addEventListener(event, () => showPosition(video.currentTime));
  }
});
