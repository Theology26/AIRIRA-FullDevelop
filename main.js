/* ============ Loader ============ */
function hideLoader() {
  setTimeout(() => {
    const loader = document.getElementById('loader');
    if (loader) loader.classList.add('done');
  }, 1400);
}

if (document.readyState === 'complete') {
  hideLoader();
} else {
  window.addEventListener('load', hideLoader);
}

/* ============ Router ============ */
const pages = ['home', 'predict', 'result', 'how'];

function go(id) {
  if (!pages.includes(id)) id = 'home';
  pages.forEach(p => document.getElementById('page-' + p).classList.toggle('active', p === id));
  document.querySelectorAll('[data-nav]').forEach(a => a.classList.toggle('active', a.dataset.nav === id));
  document.getElementById('mobileMenu').classList.remove('open');
  window.scrollTo({ top: 0, behavior: 'instant' });
  requestAnimationFrame(observeReveals);
}

document.addEventListener('click', e => {
  const a = e.target.closest('[data-nav]');
  if (a) {
    e.preventDefault();
    go(a.dataset.nav);
  }
});

document.getElementById('burger').addEventListener('click', () => {
  document.getElementById('mobileMenu').classList.toggle('open');
});

/* ============ Navbar Scroll ============ */
window.addEventListener('scroll', () => {
  document.getElementById('nav').classList.toggle('scrolled', scrollY > 40);
});

/* ============ Reveal on Scroll ============ */
const io = new IntersectionObserver(es => es.forEach(x => {
  if (x.isIntersecting) {
    x.target.classList.add('in');
    io.unobserve(x.target);
  }
}), { threshold: .12 });

function observeReveals() {
  document.querySelectorAll('.rv:not(.in)').forEach(el => io.observe(el));
}
observeReveals();

/* ============ Marquee Duplicate ============ */
const mq = document.getElementById('mqTrack');
if (mq) mq.innerHTML += mq.innerHTML;

/* ============ Count Up ============ */
const cio = new IntersectionObserver(es => es.forEach(x => {
  if (!x.isIntersecting) return;
  cio.unobserve(x.target);
  const el = x.target, end = +el.dataset.count, suf = el.dataset.suffix || '', t0 = performance.now();
  (function tick(t) {
    const p = Math.min(1, (t - t0) / 1400), e = 1 - Math.pow(1 - p, 3);
    el.textContent = Math.round(end * e) + suf;
    if (p < 1) requestAnimationFrame(tick);
  })(t0);
}), { threshold: .5 });

document.querySelectorAll('[data-count]').forEach(el => cio.observe(el));

/* ============ Models Cascade ============ */
const MODELS = {
  Toyota: ['Avanza', 'Agya', 'Calya', 'Innova', 'Rush', 'Fortuner', 'Vios', 'Yaris', 'Raize'],
  Honda: ['Brio', 'Mobilio', 'BR-V', 'HR-V', 'CR-V', 'City', 'Jazz'],
  Daihatsu: ['Xenia', 'Ayla', 'Sigra', 'Terios', 'Gran Max', 'Sirion'],
  Suzuki: ['Ertiga', 'Karimun Wagon R', 'APV', 'Swift', 'Baleno', 'XL7', 'Ignis'],
  Mitsubishi: ['Xpander', 'Pajero Sport', 'Mirage', 'Triton', 'L300'],
  Nissan: ['Livina', 'March', 'Serena', 'Grand Livina'],
  Wuling: ['Confero', 'Cortez', 'Almaz', 'Formo']
};

const merkSel = document.getElementById('f_merk');
const modelSel = document.getElementById('f_model');

merkSel.addEventListener('change', () => {
  const list = MODELS[merkSel.value] || ['Lainnya'];
  modelSel.innerHTML = '<option value="">Pilih model</option>' + list.map(m => '<option>' + m + '</option>').join('');
  modelSel.disabled = false;
});

/* ============ Rupiah Mask ============ */
const beli = document.getElementById('f_beli');
beli.addEventListener('input', () => {
  const d = beli.value.replace(/\D/g, '');
  beli.value = d ? Number(d).toLocaleString('id-ID') : '';
});
const fmtIDR = n => 'Rp ' + Math.round(n).toLocaleString('id-ID');
const MODEL_ORDER = ['CatBoost', 'XGBoost', 'LightGBM'];

/* ============ Validation ============ */
function setErr(input, msgEl, bad) {
  input.classList.toggle('err', bad);
  msgEl.classList.toggle('show', bad);
  return !bad;
}

document.querySelectorAll('#predictForm input, #predictForm select').forEach(el => {
  el.addEventListener('input', () => {
    el.classList.remove('err');
    const m = el.closest('.field').querySelector('.emsg');
    if (m) m.classList.remove('show');
  });
  el.addEventListener('change', () => {
    el.classList.remove('err');
    const m = el.closest('.field').querySelector('.emsg');
    if (m) m.classList.remove('show');
  });
});

/* ============ Real ML API Submission ============ */
const predictForm = document.getElementById('predictForm');

if (predictForm) {
  predictForm.addEventListener('submit', async event => {
    event.preventDefault();

    const fields = [
      'f_merk', 'f_model', 'f_tahun', 'f_km', 'f_mesin', 'f_warna',
      'f_drivetrain', 'f_bodytype', 'f_lokasi', 'f_beli', 'f_thbeli'
    ];
    let valid = true;

    fields.forEach(id => {
      const el = document.getElementById(id);
      if (!el || !el.closest('.field')) return;
      const required = el.hasAttribute('required');
      if (required && !el.value.trim()) {
        el.classList.add('err');
        const msg = el.closest('.field').querySelector('.emsg');
        if (msg) msg.classList.add('show');
        valid = false;
      }
    });

    ['transmisi', 'bbm', 'kecelakaan', 'banjir', 'goresan', 'kondisi', 'mesin'].forEach(name => {
      if (!document.querySelector(`input[name="${name}"]:checked`)) {
        const input = document.querySelector(`input[name="${name}"]`);
        if (input) {
          const field = input.closest('.field');
          field.classList.add('field-error');
          const msg = field.querySelector('.emsg');
          if (msg) msg.classList.add('show');
        }
        valid = false;
      }
    });

    if (!valid) {
      predictForm.querySelector('.err, .field-error')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      return;
    }

    const value = id => document.getElementById(id).value;
    const radio = name => document.querySelector(`input[name="${name}"]:checked`)?.value || '';
    const payload = {
      year: Number(value('f_tahun')),
      odometer_km: Number(value('f_km')),
      engine_cc: Number(value('f_mesin')),
      buy_price_idr: Number(value('f_beli').replace(/\D/g, '')),
      buy_year: Number(value('f_thbeli')),
      manufacturer: value('f_merk'),
      model: value('f_model'),
      transmission: radio('transmisi'),
      fuel: radio('bbm'),
      body_type: value('f_bodytype'),
      drive: value('f_drivetrain').toLowerCase(),
      paint_color: value('f_warna'),
      accident: radio('kecelakaan'),
      flood: radio('banjir'),
      scratches: radio('goresan'),
      condition: radio('kondisi'),
      engine_condition: radio('mesin'),
      location: value('f_lokasi')
    };

    const analyzing = document.getElementById('analyzing');
    const button = document.getElementById('btnPredict');
    analyzing?.classList.add('show');
    button.disabled = true;

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Prediksi gagal dijalankan.');

      document.getElementById('rVehicle').textContent = `${payload.year} ${payload.manufacturer} ${payload.model}`;
      document.getElementById('rMeta').textContent =
        `${payload.odometer_km.toLocaleString('id-ID')} km · ${payload.transmission} · ${payload.fuel} · ${payload.body_type}`;
      document.getElementById('rMarket').textContent = fmtIDR(result.estimate_idr);
      document.getElementById('rCepat').textContent = fmtIDR(result.fast_idr);
      document.getElementById('rWajar').textContent = fmtIDR(result.fair_idr);
      document.getElementById('rMax').textContent = fmtIDR(result.maximum_idr);
      const modelPredictions = MODEL_ORDER.map(name => [name, result.model_predictions_idr[name]]);
      document.getElementById('rModelValues').innerHTML = modelPredictions
        .map(([name, price]) => `<div class="model-value"><span>${name}</span><b>${fmtIDR(price)}</b></div>`)
        .join('');

      const pl = document.getElementById('rPlNum');
      pl.textContent = fmtIDR(Math.abs(result.profit_idr));
      pl.classList.toggle('profit', result.profit_idr >= 0);
      pl.classList.toggle('loss', result.profit_idr < 0);
      document.getElementById('rPlSub').textContent =
        result.profit_idr >= 0 ? 'Potensi keuntungan terhadap harga beli' : 'Potensi kerugian terhadap harga beli';
      document.getElementById('rPlBar').style.width =
        `${Math.min(100, Math.max(3, Math.abs(result.profit_idr) / payload.buy_price_idr * 100))}%`;

      document.getElementById('rCond').innerHTML = [
        ['Tahun', payload.year],
        ['Kilometer', `${payload.odometer_km.toLocaleString('id-ID')} km`],
        ['Kondisi', payload.condition],
        ['Mesin', payload.engine_condition],
        ['Kecelakaan', payload.accident],
        ['Banjir', payload.flood],
        ['Goresan', payload.scratches]
      ].map(([label, val]) => `<div><span>${label}</span><b>${val}</b></div>`).join('');

      drawModelComparison(modelPredictions);
      go('result');
      document.getElementById('navResult').style.display = '';
      document.getElementById('mnavResult').style.display = '';
    } catch (error) {
      alert(error.message);
    } finally {
      analyzing?.classList.remove('show');
      button.disabled = false;
    }
  });
}

function drawModelComparison(entries) {
  const canvas = document.getElementById('rChart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  const values = entries.map(([, value]) => value);
  const labels = entries.map(([name]) => name);
  const modelColors = { CatBoost: '#1FAE6A', XGBoost: '#AFC4F8', LightGBM: '#7A7F87' };
  const min = Math.min(0, ...values);
  const max = Math.max(...values) * 1.45;
  const left = 150;
  const right = 40;
  const top = 40;
  const bottom = 55;
  const chartWidth = width - left - right;
  const chartHeight = height - top - bottom;

  ctx.font = '22px Figtree, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#1B1D21';
  values.forEach((value, index) => {
    const y = top + (chartHeight / (values.length - 1)) * index;
    const ratio = value / Math.max(1, max - min);
    const barWidth = chartWidth * ratio;
    ctx.fillStyle = '#7A7F87';
    ctx.fillText(labels[index], 24, y);
    ctx.fillStyle = modelColors[labels[index]];
    ctx.fillRect(left, y - 20, barWidth, 40);
    ctx.fillStyle = '#1B1D21';
    ctx.fillText(fmtIDR(value), left + barWidth + 16, y);
  });
}