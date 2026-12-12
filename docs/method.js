(() => {
  const panel = document.querySelector('.method-animation');
  const find = selector => panel.querySelector(selector);
  const buttons = [...panel.querySelectorAll('[data-i]')];
  const camera = find('#rgb');
  const lidar = find('#lid');
  const steps = [
    ['Train the two streams', 'Both streams learn from noisy latents. During training, JoLI sometimes drops LiDAR-to-RGB attention so the camera stream also learns to work alone.'],
    ['Generate RGB and LiDAR together', 'From the initial image and planned path, the streams exchange ray-aligned features as they denoise. Both outputs show the same instant of the generated turn.'],
    ['Generate RGB with LiDAR off', 'The same checkpoint follows the same planned turn using only the RGB stream. The camera video shown here was generated with the LiDAR branch removed.']
  ];
  const paths = [...panel.querySelectorAll('.signal, .cross > g')].map(group => {
    const path = group.querySelector('path');
    return {group, path, length: path.getTotalLength(), dot: group.querySelector('circle')};
  });
  const duration = 6;
  let stage = 0, time = 0, previous = null, frame = 0, visible = false;
  let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;

  function draw() {
    find('.bar').style.width = (100 * time / duration) + '%';
    for (const {group, path, length, dot} of paths) {
      const cross = group.parentElement.classList.contains('cross');
      const dropped = stage === 0 && group.id === 'lidarToRgb' && time > 3.7 && time < 5.4;
      const inactive = stage === 2 && (cross || group.classList.contains('laser'));
      dot.style.visibility = dropped || inactive ? 'hidden' : 'visible';
      group.style.opacity = dropped ? '.25' : '';
      const point = path.getPointAtLength(length * ((time / (cross ? 1.4 : 5)) % 1));
      dot.setAttribute('cx', point.x);
      dot.setAttribute('cy', point.y);
    }
  }

  function tick(now) {
    if (previous !== null) time += Math.min(.1, (now - previous) / 1000);
    previous = now;
    if (time >= duration) {
      select((stage + 1) % steps.length);
      return;
    }
    draw();
    frame = requestAnimationFrame(tick);
  }

  function refreshPlayback() {
    cancelAnimationFrame(frame);
    previous = null;
    const active = playing && visible && !document.hidden;
    for (const video of [camera, lidar]) {
      if (active && stage !== 0 && (video === camera || stage === 1)) video.play().catch(() => {});
      else video.pause();
    }
    find('#play').textContent = playing ? 'Pause' : 'Play';
    if (active) frame = requestAnimationFrame(tick);
  }

  function select(index) {
    stage = index;
    time = 0;
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === stage)));
    find('#heading').textContent = steps[stage][0];
    find('#desc').textContent = steps[stage][1];
    find('.board').classList.toggle('off', stage === 2);
    find('.board').classList.toggle('training', stage === 0);
    find('#targets').toggleAttribute('hidden', stage !== 0);
    find('#lidarInputNote').toggleAttribute('hidden', stage !== 1);
    find('#cam').toggleAttribute('hidden', stage === 0);
    find('#cloud').toggleAttribute('hidden', stage !== 1);
    if (stage !== 0) camera.src = 'media/method/' + (stage === 1 ? 'joint.webm' : 'off.webm');
    if (stage === 1) lidar.currentTime = 0;
    draw();
    refreshPlayback();
  }

  buttons.forEach((button, i) => button.addEventListener('click', () => select(i)));
  find('#play').addEventListener('click', () => { playing = !playing; refreshPlayback(); });
  document.addEventListener('visibilitychange', refreshPlayback);
  select(0);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    refreshPlayback();
  }).observe(panel);
})();
