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

/* ============ Demo Estimator ============ */
function demoEstimate(d) {
  const now = 2026, age = Math.max(0, now - d.tahun);
  let v = d.beli * Math.max(.22, Math.pow(.87, age));
  v *= 1 - Math.min(.16, d.km / 12000 * .011);
  
  const body = { 'Sangat Baik': 1, 'Baik': .95, 'Cukup': .85, 'Buruk': .72 }[d.kondisi];
  const eng = { 'Sangat Baik': 1, 'Baik': .96, 'Perlu Perawatan': .85, 'Bermasalah': .68 }[d.mesin];
  
  v *= body * eng;
  if (d.kecelakaan === 'Ya') v *= .91;
  if (d.banjir === 'Ya') v *= .88;
  if (d.goresan === 'Sedikit') v *= .97; else if (d.goresan === 'Banyak') v *= .93;
  v *= { Toyota: 1.04, Honda: 1.03, Daihatsu: 1, Suzuki: .97, Mitsubishi: .98, Nissan: .97, Wuling: .96 }[d.merk] || .96;
  if (d.transmisi === 'Otomatis') v *= 1.03;
  if (d.lokasi === 'Jabodetabek') v *= 1.02; else if (['Sumatera', 'Indonesia Timur', 'Kalimantan', 'Sulawesi'].includes(d.lokasi)) v *= .96;

  // Penyesuaian kalkulasi demo berbasis warna, drivetrain, dan body type
  if (['Hitam', 'Putih', 'Perak (Silver)'].includes(d.warna)) v *= 1.01; // Warna populer favorit pasar
  if (['AWD', '4WD'].includes(d.drivetrain)) v *= 1.03;
  
  const market = Math.round(v / 1e5) * 1e5;
  return {
    market,
    cepat: market * .93,
    wajar: market,
    max: market * 1.07,
    models: [
      Math.round(market * .985 / 1e5) * 1e5,
      Math.round(market * 1.008 / 1e5) * 1e5,
      Math.round(market * .968 / 1e5) * 1e5
    ]
  };
}