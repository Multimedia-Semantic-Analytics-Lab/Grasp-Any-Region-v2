/* Layout preferences are independent of model requests. */
(() => {
  const workspace = document.querySelector('.workspace');
  const sidebar = document.querySelector('.right-column');
  const storageKey = 'gar-web-layout-v1';
  let sizes = {};
  try { sizes = JSON.parse(localStorage.getItem(storageKey)) || {}; } catch (_) {}
  if (typeof sizes !== 'object' || Array.isArray(sizes)) sizes = {};
  const definitions = {
    'resize-columns': ['--sidebar-width', 'x', -1, () => [240, Math.max(240, workspace.clientWidth - 340)]],
    'resize-upper': ['--upper-height', 'y', 1, () => [440, 1200]],
    'resize-regions': ['--regions-height', 'y', 1, () => [110, Math.max(110, sidebar.clientHeight - 234)]],
    'resize-output': ['--output-height', 'y', 1, () => [160, 1000]],
  };
  const value = name => parseFloat(getComputedStyle(workspace).getPropertyValue(name));
  const save = () => { try { localStorage.setItem(storageKey, JSON.stringify(sizes)); } catch (_) {} };
  function apply() {
    for (const [id, [name, , , bounds]] of Object.entries(definitions)) {
      const [min, max] = bounds();
      if (Number.isFinite(sizes[name])) {
        workspace.style.setProperty(name, `${Math.max(min, Math.min(max, sizes[name]))}px`);
      }
      // A reduced upper panel must also keep Input usable with default sizes.
      const current = value(name);
      if (current < min || current > max) workspace.style.setProperty(name, `${Math.max(min, Math.min(max, current))}px`);
      const handle = document.getElementById(id);
      handle.setAttribute('aria-valuemin', min);
      handle.setAttribute('aria-valuemax', max);
      handle.setAttribute('aria-valuenow', Math.round(value(name)));
    }
  }
  for (const [id, [name, axis, direction]] of Object.entries(definitions)) {
    const handle = document.getElementById(id);
    handle.title = 'Drag to resize · Double-click to reset';
    let drag;
    handle.addEventListener('pointerdown', event => {
      if (event.button !== 0) return;
      event.preventDefault();
      drag = {pointer: event.pointerId, position: axis === 'x' ? event.clientX : event.clientY, size: value(name)};
      handle.setPointerCapture(event.pointerId);
      handle.classList.add('dragging');
      document.body.classList.add('resizing');
    });
    handle.addEventListener('pointermove', event => {
      if (!drag || drag.pointer !== event.pointerId) return;
      const delta = (axis === 'x' ? event.clientX : event.clientY) - drag.position;
      sizes[name] = drag.size + direction * delta;
      apply();
    });
    const finish = () => {
      if (!drag) return;
      drag = null;
      sizes[name] = value(name);
      handle.classList.remove('dragging');
      document.body.classList.remove('resizing');
      save();
    };
    handle.addEventListener('pointerup', finish);
    handle.addEventListener('pointercancel', finish);
    handle.addEventListener('lostpointercapture', finish);
    handle.addEventListener('keydown', event => {
      const keys = axis === 'x' ? ['ArrowLeft', 'ArrowRight'] : ['ArrowUp', 'ArrowDown'];
      if (!keys.includes(event.key)) return;
      event.preventDefault();
      sizes[name] = value(name) + (event.key === keys[0] ? -10 : 10) * direction;
      apply();
      sizes[name] = value(name);
      save();
    });
    handle.addEventListener('dblclick', () => {
      delete sizes[name];
      workspace.style.removeProperty(name);
      apply();
      save();
    });
  }
  new ResizeObserver(apply).observe(workspace);
  window.addEventListener('resize', apply);
  apply();
})();
