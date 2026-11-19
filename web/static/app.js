const dropzone   = document.getElementById('dropzone');
const fileInput  = document.getElementById('fileInput');
const fileChip   = document.getElementById('fileChip');
const dropTitle  = document.getElementById('dropTitle');
const previewWrap = document.getElementById('previewWrap');
const preview    = document.getElementById('preview');
const goBtn      = document.getElementById('goBtn');
const resetBtn   = document.getElementById('resetBtn');
const busy       = document.getElementById('busy');
const emptyState = document.getElementById('emptyState');
const resultBody = document.getElementById('resultBody');

const modelSelect = document.getElementById('modelSelect');
const MODELS = Object.fromEntries((window.MODELS || []).map(m => [m.id, m]));

let currentFile = null;

const fmtPct = x => (x * 100).toFixed(1) + '%';
const fmtBytes = n => n < 1024 ? n + ' B'
                     : n < 1024 * 1024 ? (n / 1024).toFixed(1) + ' KB'
                     : (n / 1024 / 1024).toFixed(1) + ' MB';

function setFile(f) {
  if (!f) return;
  if (!f.type.startsWith('image/')) {
    alert('Please choose an image file (JPG / PNG).');
    return;
  }
  currentFile = f;
  goBtn.disabled = false;
  resetBtn.classList.remove('hidden');
  dropzone.classList.add('has-file');
  dropTitle.textContent = 'Image ready — click "Analyze image"';
  fileChip.textContent = f.name + '  ·  ' + fmtBytes(f.size);

  const reader = new FileReader();
  reader.onload = e => {
    preview.src = e.target.result;
    previewWrap.classList.add('visible');
  };
  reader.readAsDataURL(f);
}

function resetAll() {
  currentFile = null;
  fileInput.value = '';
  goBtn.disabled = true;
  resetBtn.classList.add('hidden');
  dropzone.classList.remove('has-file');
  dropTitle.textContent = 'Click or drop an image here';
  fileChip.textContent = '';
  preview.src = '';
  previewWrap.classList.remove('visible');
  emptyState.classList.remove('hidden');
  resultBody.classList.add('hidden');
}

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener('change', e => setFile(e.target.files[0]));

['dragenter', 'dragover'].forEach(ev =>
  dropzone.addEventListener(ev, e => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.add('drag');
  })
);
dropzone.addEventListener('dragleave', e => {
  e.preventDefault();
  e.stopPropagation();
  if (e.target === dropzone) dropzone.classList.remove('drag');
});
dropzone.addEventListener('drop', e => {
  e.preventDefault();
  e.stopPropagation();
  dropzone.classList.remove('drag');
  const f = e.dataTransfer.files && e.dataTransfer.files[0];
  if (f) setFile(f);
});

resetBtn.addEventListener('click', resetAll);

function showModel(id) {
  const m = MODELS[id];
  if (!m) return;
  document.getElementById('versionBadge').textContent = m.id;
  document.getElementById('versionBadge').classList.toggle('old', !m.default);
  document.getElementById('defaultTag').classList.toggle('hidden', !m.default);
  document.getElementById('modelDesc').textContent = m.description;
  document.getElementById('modelDescHe').textContent = m.description_he;
  document.getElementById('modelTrained').textContent = m.trained_at;
  document.getElementById('statBinAcc').textContent = fmtPct(m.metrics.binary_accuracy);
  document.getElementById('statAuc').textContent = m.metrics.binary_roc_auc.toFixed(3);
  document.getElementById('statMcAcc').textContent = fmtPct(m.metrics.multiclass_accuracy);
  document.getElementById('metricsNote').textContent = m.metrics_note;
  document.getElementById('metricsNoteHe').textContent = m.metrics_note_he;
}

modelSelect.addEventListener('change', () => {
  showModel(modelSelect.value);
  // a result from another model would be misleading next to the new model's stats
  emptyState.classList.remove('hidden');
  resultBody.classList.add('hidden');
});
showModel(modelSelect.value);

goBtn.addEventListener('click', async () => {
  if (!currentFile) return;
  goBtn.disabled = true;
  busy.classList.add('visible');

  const fd = new FormData();
  fd.append('image', currentFile);
  fd.append('model', modelSelect.value);
  try {
    const r = await fetch('/predict', { method: 'POST', body: fd });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const j = await r.json();
    renderResult(j);
  } catch (err) {
    alert('Prediction failed: ' + err);
  } finally {
    busy.classList.remove('visible');
    goBtn.disabled = false;
  }
});

const ICON_CHECK = '<svg width="26" height="26"><use href="#i-check"/></svg>';
const ICON_WARN  = '<svg width="26" height="26"><use href="#i-warn"/></svg>';

function renderResult(j) {
  const isProblem = j.verdict === 'problem';

  emptyState.classList.add('hidden');
  resultBody.classList.remove('hidden');

  const banner = document.getElementById('verdictBanner');
  banner.classList.toggle('problem', isProblem);
  banner.classList.toggle('ok', !isProblem);

  document.getElementById('verdictIcon').innerHTML = isProblem ? ICON_WARN : ICON_CHECK;
  document.getElementById('verdictEn').textContent = isProblem
    ? 'Problem detected: ' + j.defect_type_display.en
    : 'Normal';
  document.getElementById('verdictHe').textContent = isProblem
    ? 'זוהתה בעיה: ' + j.defect_type_display.he
    : 'תקין';

  document.getElementById('confidence').textContent = fmtPct(j.main_confidence);
  const confBarWrap = document.getElementById('confBarWrap');
  confBarWrap.classList.toggle('problem-bar', isProblem);
  confBarWrap.classList.toggle('ok-bar', !isProblem);
  document.getElementById('confBar').style.width = (j.main_confidence * 100).toFixed(1) + '%';

  const defectBlock = document.getElementById('defectBlock');
  if (isProblem) {
    defectBlock.classList.remove('hidden');
    document.getElementById('defectType').textContent =
      j.defect_type_display.en + '  ·  ' + j.defect_type_display.he;
    document.getElementById('defectConf').textContent = fmtPct(j.defect_confidence);
    document.getElementById('defectBar').style.width =
      (j.defect_confidence * 100).toFixed(1) + '%';

    const list = document.getElementById('top3List');
    list.innerHTML = '';
    j.top3_defects.forEach(d => {
      const li = document.createElement('li');
      li.innerHTML =
        '<span class="name">' + d.display.en + ' / ' + d.display.he + '</span>' +
        '<span class="mini-bar"><div style="width:' + (d.prob * 100).toFixed(1) + '%"></div></span>' +
        '<span class="pct">' + fmtPct(d.prob) + '</span>';
      list.appendChild(li);
    });
  } else {
    defectBlock.classList.add('hidden');
  }

  if (j.model) {
    document.getElementById('resultModel').textContent = j.model.name;
    document.getElementById('resultModelHe').textContent = j.model.name_he;
    document.getElementById('resultBinAcc').textContent = fmtPct(j.model.metrics.binary_accuracy);
    document.getElementById('resultMcAcc').textContent = fmtPct(j.model.metrics.multiclass_accuracy);
  }

  if (window.innerWidth < 880) {
    resultBody.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}
