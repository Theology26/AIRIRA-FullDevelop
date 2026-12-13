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

/* ============ Router & Anchor Scroll ============ */
const pages = ['home', 'predict', 'result', 'how'];

function go(id, scrollInstant = false) {
  if (!pages.includes(id)) id = 'home';
  pages.forEach(p => {
    const el = document.getElementById('page-' + p);
    if (el) el.classList.toggle('active', p === id);
  });
  document.querySelectorAll('[data-nav]').forEach(a => a.classList.toggle('active', a.dataset.nav === id));
  document.querySelectorAll('.nav-links [data-jump]').forEach(a => a.classList.remove('active'));
  document.getElementById('mobileMenu').classList.remove('open');
  if (!scrollInstant) window.scrollTo({ top: 0, behavior: 'instant' });
  requestAnimationFrame(observeReveals);
}

const dashboardSections = ['wawasan-pasar', 'bab-1', 'bab-2', 'cek-iklan'];

function jumpToAnchor(anchorId) {
  go('home', true);
  if (dashboardSections.includes(anchorId)) {
    document.querySelectorAll('.nav-links a').forEach(a => a.classList.remove('active'));
    document.querySelectorAll('.nav-links [data-jump="wawasan-pasar"]').forEach(a => a.classList.add('active'));
  }
  document.getElementById('mobileMenu').classList.remove('open');
  requestAnimationFrame(() => {
    const target = document.getElementById(anchorId);
    if (!target) return;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    target.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
    if (history.replaceState) history.replaceState(null, '', '#' + anchorId);
  });
}

document.addEventListener('click', e => {
  const jumpEl = e.target.closest('[data-jump]');
  if (jumpEl) {
    e.preventDefault();
    jumpToAnchor(jumpEl.dataset.jump);
    return;
  }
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
  Toyota: ['Avanza', 'Agya', 'Calya', 'Innova', 'Rush', 'Fortuner', 'Vios', 'Yaris', 'Raize', 'Camry', 'Corolla', 'RAV4', 'Prius', 'Highlander', 'Land Cruiser', 'Alphard'],
  Honda: ['Brio', 'Mobilio', 'BR-V', 'HR-V', 'CR-V', 'City', 'Jazz', 'Accord', 'Civic', 'Odyssey', 'Pilot', 'Fit'],
  Daihatsu: ['Xenia', 'Ayla', 'Sigra', 'Terios', 'Gran Max', 'Sirion'],
  Suzuki: ['Ertiga', 'Karimun Wagon R', 'APV', 'Swift', 'Baleno', 'XL7', 'Ignis'],
  Mitsubishi: ['Xpander', 'Pajero Sport', 'Mirage', 'Triton', 'L300', 'Outlander', 'Lancer', 'Eclipse'],
  Nissan: ['Livina', 'March', 'Serena', 'Grand Livina', 'Altima', 'Sentra', 'Rogue', 'Murano'],
  Wuling: ['Confero', 'Cortez', 'Almaz', 'Formo'],
  Hyundai: ['Sonata', 'Elantra', 'Santa Fe', 'Tucson', 'Accent', 'Veloster', 'Creta', 'Stargazer', 'Ioniq'],
  Kia: ['Soul', 'Optima', 'Sorento', 'Forte', 'Sportage', 'Rio', 'Sedona', 'Seltos'],
  Mazda: ['Mazda3', 'Mazda6', 'CX-5', 'CX-9', 'CX-3', 'Mazda2'],
  BMW: ['3 Series', '5 Series', '328i', '528i', 'X1', 'X3', 'X5'],
  'Mercedes-Benz': ['C-Class', 'E-Class', 'S-Class', 'M-Class', 'GL-Class', 'CLA'],
  Volkswagen: ['Jetta', 'Passat', 'Tiguan', 'Golf', 'GTI', 'Beetle', 'Polo'],
  Ford: ['F-150', 'Escape', 'Explorer', 'Focus', 'Mustang', 'Fusion', 'Edge', 'Ranger', 'Everest'],
  Chevrolet: ['Silverado 1500', 'Equinox', 'Malibu', 'Cruze', 'Tahoe', 'Trailblazer', 'Spark'],
  Subaru: ['Outback', 'Forester', 'Impreza', 'Legacy', 'WRX', 'Crosstrek'],
  Jeep: ['Wrangler', 'Grand Cherokee', 'Cherokee', 'Compass', 'Patriot'],
  Lexus: ['RX 350', 'ES 350', 'IS 250', 'NX', 'LX'],
  Audi: ['A4', 'A6', 'A3', 'Q5', 'Q7', 'A5']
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
const fmtIDR = n => (Number.isFinite(Number(n)) ? 'Rp ' + Math.round(Number(n)).toLocaleString('id-ID') : '-');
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
    const field = el.closest('.field');
    field?.classList.remove('field-error');
    const m = field?.querySelector('.emsg');
    if (m) m.classList.remove('show');
  });
  el.addEventListener('change', () => {
    el.classList.remove('err');
    const field = el.closest('.field');
    field?.classList.remove('field-error');
    const m = field?.querySelector('.emsg');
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
      cylinders: value('f_silinder') || 'auto',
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

    const galat = document.getElementById('predictError');
    if (galat) {
      galat.hidden = true;
      galat.textContent = '';
    }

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
      let result;
      try {
        result = await response.json();
      } catch {
        throw new Error('Respons server tidak terbaca. Coba lagi.');
      }
      if (!response.ok) throw new Error(result.error || 'Prediksi gagal dijalankan.');

      go('result');
      renderResult(payload, result);
      simpanRiwayat(payload, result);
      renderRiwayat();
      document.getElementById('navResult').style.display = '';
      document.getElementById('mnavResult').style.display = '';
    } catch (error) {
      if (galat) {
        galat.textContent = error.message || 'Prediksi gagal dijalankan. Periksa koneksi lalu coba lagi.';
        galat.hidden = false;
        galat.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    } finally {
      analyzing?.classList.remove('show');
      button.disabled = false;
    }
  });
}

let rChartEntries = null;
let rChartResizeBound = false;

function drawModelComparison(entries) {
  const canvas = document.getElementById('rChart');
  if (!canvas) return;
  rChartEntries = entries;
  if (!rChartResizeBound) {
    rChartResizeBound = true;
    let resizeTimer;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        const page = document.getElementById('page-result');
        if (rChartEntries && page?.classList.contains('active')) drawModelComparison(rChartEntries);
      }, 150);
    });
  }

  const ctx = canvas.getContext('2d');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = canvas.clientWidth || 900;
  const narrow = cssW < 700;
  const cssH = narrow ? 250 : 300;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const valid = entries.filter(([, value]) => Number.isFinite(value));
  if (!valid.length) return;
  const values = valid.map(([, value]) => value);
  const modelColors = { CatBoost: '#1FAE6A', XGBoost: '#AFC4F8', LightGBM: '#7A7F87' };

  const dataMin = Math.min(...values);
  const dataMax = Math.max(...values);
  const sorted = [...values].sort((a, b) => a - b);
  const median = sorted.length % 2
    ? sorted[(sorted.length - 1) / 2]
    : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2;
  const axisMax = Math.max(dataMax * (narrow ? 2.2 : 1.45), 1);
  const left = narrow ? 86 : 150;
  const right = narrow ? 10 : 40;
  const top = narrow ? 36 : 40;
  const bottom = narrow ? 46 : 55;
  const chartWidth = cssW - left - right;
  const chartHeight = cssH - top - bottom;
  const xOf = value => left + chartWidth * (Math.max(0, value) / axisMax);

  ctx.fillStyle = 'rgba(31, 174, 106, 0.10)';
  ctx.fillRect(xOf(dataMin), top - 14, Math.max(2, xOf(dataMax) - xOf(dataMin)), chartHeight + 28);

  ctx.font = narrow ? '600 13px Figtree, sans-serif' : '22px Figtree, sans-serif';
  ctx.textBaseline = 'middle';
  valid.forEach(([name, value], index) => {
    const y = top + (valid.length === 1 ? chartHeight / 2 : (chartHeight / (valid.length - 1)) * index);
    ctx.fillStyle = '#7A7F87';
    ctx.fillText(name, narrow ? 4 : 24, y);
    ctx.fillStyle = modelColors[name] || '#7A7F87';
    const barH = narrow ? 24 : 40;
    ctx.fillRect(left, y - barH / 2, Math.max(2, xOf(value) - left), barH);
    ctx.fillStyle = '#1B1D21';
    ctx.fillText(fmtIDR(value), xOf(value) + (narrow ? 8 : 16), y);
  });

  ctx.strokeStyle = '#15905A';
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 6]);
  ctx.beginPath();
  ctx.moveTo(xOf(median), top - 14);
  ctx.lineTo(xOf(median), top + chartHeight + 14);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = '#15905A';
  ctx.font = narrow ? '600 12px Figtree, sans-serif' : '600 16px Figtree, sans-serif';
  ctx.textAlign = 'center';
  const halfLabel = narrow ? 58 : 70;
  const labelX = Math.min(Math.max(xOf(median), left + halfLabel), cssW - right - halfLabel);
  ctx.fillText(`Median ${fmtIDR(median)}`, labelX, top - 26);
  ctx.textAlign = 'left';
}

function posisiPinPct(buyIdr, lowIdr, highIdr) {
  if (buyIdr < lowIdr) return Math.max(5, Math.min(23, (buyIdr / Math.max(1, lowIdr)) * 25));
  if (buyIdr > highIdr) return Math.min(95, 75 + ((buyIdr - highIdr) / Math.max(1, highIdr)) * 45);
  return 25 + ((buyIdr - lowIdr) / Math.max(1, highIdr - lowIdr)) * 50;
}

function buildInsight(result) {
  const bagian = [];
  const buyPrice = Number(result.buy_price_idr) || 0;
  const mid = result.consensus_mid_idr;
  const profit = Number(result.profit_idr) || 0;

  if (buyPrice > 0 && result.profit_pct != null) {
    if (profit >= 0) {
      bagian.push(`Harga beli ${fmtIDR(buyPrice)} berada ${fmtPct(result.profit_pct)} di bawah harga rekomendasi ${fmtIDR(mid)}, menyisakan ruang margin ${fmtIDR(profit)} sebelum biaya jual seperti balik nama dan komisi.`);
    } else {
      bagian.push(`Harga beli ${fmtIDR(buyPrice)} melebihi harga rekomendasi ${fmtIDR(mid)} sebesar ${fmtPct(result.profit_pct)}. Tanpa tawar-menawar, posisi ini berisiko rugi saat dijual ulang.`);
    }
  }

  const faktorMap = Object.fromEntries((result.dampak_faktor || []).map(f => [f.faktor, f]));
  const risiko = [
    ['Riwayat banjir', 'Riwayat banjir menekan valuasi', 'Gunakan angka itu sebagai dasar penawaran dan anggarkan biaya servis besar-besaran.'],
    ['Riwayat kecelakaan', 'Riwayat kecelakaan memangkas valuasi', 'Pastikan catatan perbaikan tersedia sebelum mempertimbangkan harga di bawah rekomendasi.'],
    ['Jarak tempuh', 'Jarak tempuh di atas median data menekan valuasi', 'Bandingkan unit dengan kilometer serupa sebelum menilai tawaran.'],
    ['Kondisi mobil', 'Kondisi di bawah Baik menekan valuasi', 'Perbaikan yang terdokumentasi bisa mengangkat tawaranmu.']
  ];
  risiko.forEach(([nama, kalimat, saran]) => {
    const faktor = faktorMap[nama];
    if (faktor?.berlaku && faktor.dampak_idr < 0) {
      bagian.push(`${kalimat} ${fmtIDR(Math.abs(faktor.dampak_idr))} (${fmtPct(faktor.dampak_pct)}). ${saran}`);
    }
  });

  if (result.perkiraan_kurang_pasti) {
    bagian.push(`Selisih antar model ${fmtPct(result.disagreement_pct)} tergolong lebar: perlakukan rentang sebagai perkiraan kasar dan wajib periksa kondisi fisik.`);
  } else {
    bagian.push(`Ketiga model hanya berbeda ${fmtPct(result.disagreement_pct)}: rentang ini cukup stabil sebagai acuan negosiasi.`);
  }

  return bagian.join(' ');
}

function renderResult(payload, result) {
  document.getElementById('rVehicle').textContent = `${payload.year} ${payload.manufacturer} ${payload.model}`;
  document.getElementById('rMeta').textContent = [
    `${Number(payload.odometer_km).toLocaleString('id-ID')} km`,
    payload.transmission,
    payload.fuel,
    payload.body_type,
    payload.location
  ].filter(Boolean).join(' · ');

  const low = result.consensus_low_idr;
  const mid = result.consensus_mid_idr;
  const high = result.consensus_high_idr;

  document.getElementById('rMarket').textContent = fmtIDR(mid);
  document.getElementById('rLow').textContent = fmtIDR(low);
  document.getElementById('rMid').textContent = fmtIDR(mid);
  document.getElementById('rHigh').textContent = fmtIDR(high);

  document.getElementById('rSpread').textContent =
    `Rentang ${fmtIDR(low)} sampai ${fmtIDR(high)} · Selisih ${fmtIDR(result.spread_idr)}`;

  const badge = document.getElementById('rConsensusBadge');
  badge.className = 'badge-pill ' + (result.perkiraan_kurang_pasti ? 'warn' : 'ok');
  badge.textContent = result.perkiraan_kurang_pasti
    ? `Selisih antar model ${fmtPct(result.disagreement_pct)} · kurang pasti`
    : `Selisih antar model ${fmtPct(result.disagreement_pct)} · stabil`;

  const cross = document.getElementById('rCrossCheck');
  if (result.bigdata) {
    cross.textContent =
      `Pembanding Big Data: ${fmtIDR(result.bigdata.estimate_idr)} (q10-q90 ${fmtIDR(result.bigdata.low_idr)} sampai ${fmtIDR(result.bigdata.high_idr)})`;
    cross.hidden = false;
  } else {
    cross.hidden = true;
  }

  const modelEntries = MODEL_ORDER
    .map(name => [name, result.model_predictions_idr?.[name]])
    .filter(([, value]) => Number.isFinite(value));
  document.getElementById('rModelValues').innerHTML = modelEntries
    .map(([name, price]) => `<div class="model-value"><span>${name}</span><b>${fmtIDR(price)}</b></div>`)
    .join('');
  drawModelComparison(modelEntries);

  const buyPrice = Number(result.buy_price_idr) || 0;
  const profit = Number(result.profit_idr) || 0;
  const plNum = document.getElementById('rPlNum');
  const plPct = document.getElementById('rPlPct');
  const plSub = document.getElementById('rPlSub');
  const plBar = document.getElementById('rPlBar');
  if (buyPrice > 0) {
    plNum.textContent = fmtIDR(Math.abs(profit));
    plNum.className = 'pl-num ' + (profit >= 0 ? 'up' : 'down');
    plPct.textContent = (profit >= 0 ? '+' : '-') + fmtPct(result.profit_pct);
    plPct.className = 'pl-pct ' + (profit >= 0 ? 'up' : 'down');
    plSub.textContent = profit >= 0 ? 'Potensi keuntungan terhadap harga beli' : 'Potensi kerugian terhadap harga beli';
    plBar.style.width = `${Math.min(100, Math.max(3, Math.abs(profit) / buyPrice * 100))}%`;
  } else {
    plNum.textContent = '-';
    plNum.className = 'pl-num';
    plPct.textContent = 'Harga beli nol, persentase tidak dihitung';
    plPct.className = 'pl-pct';
    plSub.textContent = 'Masukkan harga beli yang sebenarnya pada form prediksi';
    plBar.style.width = '0%';
  }

  const pinPct = posisiPinPct(buyPrice, low, high);
  document.getElementById('rPin').style.left = pinPct + '%';
  document.getElementById('rPinLbl').style.left = pinPct + '%';
  document.getElementById('rPosLow').textContent = fmtIDR(low);
  document.getElementById('rPosMid').textContent = fmtIDR(mid);
  document.getElementById('rPosHigh').textContent = fmtIDR(high);
  document.getElementById('rVerdict').textContent = result.verdict;

  document.getElementById('rFactors').innerHTML = (result.dampak_faktor || []).map(faktor => {
    const arah = faktor.dampak_idr > 0 ? '+' : faktor.dampak_idr < 0 ? '-' : '';
    const warna = faktor.dampak_idr > 0 ? 'up' : faktor.dampak_idr < 0 ? 'down' : '';
    const nilai = `${arah}${fmtIDR(Math.abs(faktor.dampak_idr))} (${arah}${fmtPct(faktor.dampak_pct)})`;
    return `<div class="factor-item">
      <div class="fi-top"><span>${faktor.faktor}</span><b class="fi-val ${warna}">${nilai}</b></div>
      <div class="fi-note">${faktor.keterangan}</div>
    </div>`;
  }).join('');

  document.getElementById('rInsight').textContent = buildInsight(result);

  document.getElementById('rCond').innerHTML = [
    ['Tahun', payload.year],
    ['Kilometer', `${Number(payload.odometer_km).toLocaleString('id-ID')} km`],
    ['Lokasi', payload.location],
    ['Kondisi', payload.condition],
    ['Mesin', payload.engine_condition],
    ['Kecelakaan', payload.accident],
    ['Banjir', payload.flood],
    ['Goresan', payload.scratches]
  ].map(([label, val]) => `<div class="cond-item"><span>${label}</span><b class="imp">${val}</b></div>`).join('');
}

const HISTORY_KEY = 'airira_riwayat_v1';

function bacaRiwayat() {
  let tersimpan;
  try {
    tersimpan = sessionStorage.getItem(HISTORY_KEY);
  } catch {
    return null;
  }
  if (!tersimpan) return [];
  try {
    const daftar = JSON.parse(tersimpan);
    return Array.isArray(daftar) ? daftar : [];
  } catch {
    sessionStorage.removeItem(HISTORY_KEY);
    return [];
  }
}

function simpanRiwayat(payload, result) {
  const daftar = bacaRiwayat();
  if (!daftar) return;
  daftar.unshift({ ts: Date.now(), payload, result });
  try {
    sessionStorage.setItem(HISTORY_KEY, JSON.stringify(daftar.slice(0, 5)));
  } catch (error) {
    console.warn('Riwayat sesi gagal disimpan:', error);
  }
}

function renderRiwayat() {
  const wadah = document.getElementById('rHistory');
  if (!wadah) return;
  const daftar = bacaRiwayat();
  if (daftar === null) {
    wadah.innerHTML = '<p class="history-empty">Riwayat tidak tersedia karena penyimpanan sesi browser dinonaktifkan.</p>';
    return;
  }
  if (!daftar.length) {
    wadah.innerHTML = '<p class="history-empty">Belum ada riwayat. Hasil prediksi dari sesi ini tercatat otomatis di sini.</p>';
    return;
  }
  wadah.innerHTML = daftar.map((entri, index) => {
    const p = entri.payload || {};
    const r = entri.result || {};
    const waktu = new Date(entri.ts).toLocaleString('id-ID', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
    const status = r.status_code === 'WAJAR' ? 'Wajar'
      : r.status_code === 'DI_BAWAH_RENTANG' ? 'Di bawah rentang'
      : r.status_code === 'DI_ATAS_RENTANG' ? 'Di atas rentang' : '';
    return `<button type="button" class="history-item" data-hist-index="${index}">
      <span class="h-veh">${p.year} ${p.manufacturer} ${p.model}</span>
      <b class="h-price">${fmtIDR(r.consensus_mid_idr)}</b>
      <span class="h-meta">${status} · beli ${fmtIDR(p.buy_price_idr)} · ${waktu}</span>
    </button>`;
  }).join('');
}

document.getElementById('rHistory')?.addEventListener('click', event => {
  const tombol = event.target.closest('[data-hist-index]');
  if (!tombol) return;
  const daftar = bacaRiwayat();
  const entri = daftar?.[Number(tombol.dataset.histIndex)];
  if (!entri) return;
  go('result');
  renderResult(entri.payload, entri.result);
});

/* ============ AIRIRA Wawasan Pasar (#wawasan-pasar) ============ */
const UNIT = { usdToIdr: 16000, mileToKm: 1.60934 };
const toIDR = usd => Number(usd) * UNIT.usdToIdr;
const fmtNum = n => Math.round(Number(n)).toLocaleString('id-ID');

function fmtJt(idr) {
  const jt = Math.round(Number(idr) / 1e6);
  if (Math.abs(jt) >= 1000) {
    const mil = (Math.round(jt / 100) / 10).toLocaleString('id-ID', {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1
    });
    return 'Rp ' + mil + ' miliar';
  }
  return 'Rp ' + Math.abs(jt).toLocaleString('id-ID') + ' jt';
}

function fmtPct(pct) {
  const a = Math.abs(Number(pct));
  if (a > 0 && a < 10) {
    return a.toLocaleString('id-ID', { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + '%';
  }
  return Math.round(a).toLocaleString('id-ID') + '%';
}

let chartJsPromise = null;
const storyCharts = {};
const storyCache = { meta: null, dep: null, dealer: null, api: new Map() };
let selectedBrandsB1 = ['all'];
let hasRunLiveCheck = false;

function ensureChartJs() {
  if (window.Chart) return Promise.resolve(window.Chart);
  if (chartJsPromise) return chartJsPromise;
  chartJsPromise = new Promise(resolve => {
    const s = document.createElement('script');
    s.src = 'https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js';
    s.onload = () => resolve(window.Chart);
    s.onerror = () => resolve(null);
    document.head.appendChild(s);
  });
  return chartJsPromise;
}

function hideChapter(id, reason) {
  const el = document.getElementById(id);
  if (el) el.style.display = 'none';
  console.warn('[Wawasan Pasar]', id, 'disembunyikan:', reason);
}

/* ---------- BAB 1: Seberapa cepat harganya turun? ---------- */
let bab1Loading = false;
async function loadBab1() {
  if (bab1Loading) return;
  bab1Loading = true;
  try {
    if (!storyCache.dep) {
      storyCache.dep = await fetch('/static/data/depreciation.json?v=3.1').then(r => r.json());
    }
    const dep = storyCache.dep;
    const allPts = dep?.age_curves?.all || [];
    if (allPts.length < 2) {
      hideChapter('bab-1', 'Data penyusutan tidak mencukupi.');
      return;
    }

    const drop3 = Number(dep.drop_3yr_pct || 28);
    const matchBucket = drop3 < 25 ? 'lt25' : drop3 <= 40 ? '25-40' : drop3 <= 55 ? '40-55' : 'gt55';

    const quizGrid = document.getElementById('b1QuizGrid');
    const bigStat = document.getElementById('b1BigStat');
    const bigDesc = document.getElementById('b1BigDesc');
    if (bigStat) bigStat.classList.remove('skel-line');

    quizGrid?.addEventListener('click', e => {
      const btn = e.target.closest('.quiz-btn[data-guess]');
      if (!btn) return;
      quizGrid.querySelectorAll('.quiz-btn').forEach(b => {
        b.classList.remove('selected', 'matched');
        if (b.dataset.guess === matchBucket) b.classList.add('matched');
      });
      btn.classList.add('selected');
      if (bigStat) bigStat.textContent = fmtPct(drop3);
      if (bigDesc) bigDesc.textContent = 'Rata-rata penurunan harga mobil 3 tahun di pasar AS.';
    });

    const wrap = document.getElementById('b1BrandToggles');
    if (wrap && !wrap.children.length) {
      const topBrands = ['all', ...(dep.brands || []).slice(0, 10)];
      wrap.innerHTML = topBrands.map(b => {
        const lbl = b === 'all' ? 'Semua merek' : b.toUpperCase();
        const on = selectedBrandsB1.includes(b) ? 'on' : '';
        return `<button type="button" class="brand-chip ${on}" data-b1brand="${b}">${lbl}</button>`;
      }).join('');

      wrap.addEventListener('click', e => {
        const btn = e.target.closest('[data-b1brand]');
        if (!btn) return;
        const b = btn.dataset.b1brand;
        if (selectedBrandsB1.includes(b)) {
          if (selectedBrandsB1.length > 1) {
            selectedBrandsB1 = selectedBrandsB1.filter(x => x !== b);
          }
        } else {
          if (selectedBrandsB1.length >= 3) selectedBrandsB1.shift();
          selectedBrandsB1.push(b);
        }
        wrap.querySelectorAll('.brand-chip').forEach(el => {
          el.classList.toggle('on', selectedBrandsB1.includes(el.dataset.b1brand));
        });
        renderBab1Chart();
      });
    }

    renderBab1Chart();
    updateBab1Km();
  } catch (err) {
    console.error('[Wawasan Pasar] Gagal memuat Bab 1:', err);
    hideChapter('bab-1', 'Gagal memuat data.');
  } finally {
    bab1Loading = false;
  }
}

async function renderBab1Chart() {
  const ChartLib = await ensureChartJs();
  const canvas = document.getElementById('b1AgeChart');
  const dep = storyCache.dep;
  if (!ChartLib || !canvas || !dep) return;
  if (storyCharts.b1) storyCharts.b1.destroy();

  const colors = ['#1F77B4', '#1FAE6A', '#E67E22'];
  const datasets = [];
  selectedBrandsB1.forEach((b, idx) => {
    const pts = dep.age_curves[b] || [];
    if (!pts.length) return;
    const c = colors[idx % colors.length];
    const lbl = b === 'all' ? 'Semua merek' : b.toUpperCase();
    datasets.push({
      label: lbl,
      data: pts.map(p => ({
        x: p.year != null ? p.year : ((dep.snapshot_year || 2022) - (p.age || 0)),
        y: Math.min(100, p.idx_p50)
      })),
      borderColor: c,
      borderWidth: 2.3,
      tension: 0.25,
      pointRadius: 2.5,
      fill: false
    });
    if (idx === 0) {
      datasets.push({
        label: 'Kisaran wajar (' + lbl + ')',
        data: pts.map(p => ({
          x: p.year != null ? p.year : ((dep.snapshot_year || 2022) - (p.age || 0)),
          y: Math.min(100, p.idx_p75)
        })),
        borderColor: 'transparent',
        backgroundColor: 'rgba(31,119,180,0.12)',
        fill: '+1',
        pointRadius: 0
      });
      datasets.push({
        label: '_band_low',
        data: pts.map(p => ({
          x: p.year != null ? p.year : ((dep.snapshot_year || 2022) - (p.age || 0)),
          y: Math.min(100, p.idx_p25)
        })),
        borderColor: 'transparent',
        fill: false,
        pointRadius: 0
      });
    }
  });

  storyCharts.b1 = new ChartLib(canvas, {
    type: 'line',
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      parsing: false,
      plugins: {
        legend: {
          position: 'bottom',
          labels: { filter: item => !item.text.startsWith('_') }
        },
        tooltip: {
          callbacks: {
            title: items => 'Tahun ' + items[0].parsed.x,
            label: ctx => ctx.dataset.label.startsWith('_') ? null : `${ctx.dataset.label}: ${fmtPct(ctx.parsed.y)}`
          }
        }
      },
      scales: {
        x: {
          type: 'linear',
          reverse: true,
          min: dep.min_year || 2002,
          max: dep.max_year || 2021,
          ticks: { stepSize: 3, callback: v => String(Math.round(v)) },
          title: { display: true, text: 'Tahun produksi (terbaru di kiri)' }
        },
        y: {
          min: 0,
          max: 100,
          ticks: { callback: v => v + '%' },
          title: { display: true, text: 'Harga dibanding mobil terbaru (%)' }
        }
      }
    }
  });
}

function updateBab1Km() {
  if (!storyCache.dep) {
    loadBab1();
    return;
  }
  const dep = storyCache.dep;
  if (!dep.km_effect) return;
  const seg = document.getElementById('b1SegSel')?.value || 'all';
  const slider = document.getElementById('b1KmSlider');
  const eff = dep.km_effect[seg] || dep.km_effect.all;
  if (!eff || !eff.points?.length) return;

  const targetKm = Number(slider?.value || 100000);
  const kmOf = pt => (pt.km != null ? pt.km : Math.round((pt.odo_miles || 0) * UNIT.mileToKm));
  const pts = eff.points;
  let idxPct = pts[0].idx;
  if (targetKm >= kmOf(pts[pts.length - 1])) {
    idxPct = pts[pts.length - 1].idx;
  } else if (targetKm > kmOf(pts[0])) {
    let hi = 1;
    while (kmOf(pts[hi]) < targetKm) hi++;
    const lo = hi - 1;
    const span = kmOf(pts[hi]) - kmOf(pts[lo]);
    idxPct = pts[lo].idx + ((targetKm - kmOf(pts[lo])) / span) * (pts[hi].idx - pts[lo].idx);
  }
  const kmText = fmtNum(targetKm);
  document.getElementById('b1KmVal').textContent = `${kmText} km`;
  const keepPct = Math.min(100, Math.round(idxPct));
  const drop10k = fmtPct(eff.pct_drop_per_10k_km);
  document.getElementById('b1KmText').textContent =
    `Di ${kmText} km, harga tinggal sekitar ${keepPct}% dibanding mobil yang kilometernya masih rendah. Tiap +10.000 km, harga turun sekitar ${drop10k}.`;
}

/* ---------- BAB 2: Dealer atau perorangan? ---------- */
async function loadBab2() {
  try {
    if (!storyCache.dealer) {
      storyCache.dealer = await fetch('/static/data/dealer_vs_c2c.json?v=3.1').then(r => r.json());
    }
    const d = storyCache.dealer;
    if (!d?.available || !d.brands?.length || d.n_cells < 30) {
      hideChapter('bab-2', 'Data perbandingan dealer dan perorangan tidak mencukupi.');
      return;
    }

    const totalPct = fmtPct(d.overall_pct_diff);
    const arah = d.overall_pct_diff >= 0 ? 'lebih mahal' : 'lebih murah';
    const titleEl = document.getElementById('b2Title');
    titleEl.classList.remove('skel-text');
    titleEl.textContent = `Beli di dealer? Di pasar AS, harganya ${totalPct} ${arah} untuk mobil yang sama.`;
    document.getElementById('b2BigStat').textContent = totalPct;
    document.getElementById('b2TopTotal').textContent =
      `Rata-rata seluruh merek di pasar AS: ${totalPct} ${arah} di dealer`;

    const ChartLib = await ensureChartJs();
    const canvas = document.getElementById('b2DealerChart');
    if (!ChartLib || !canvas) return;
    if (storyCharts.b2) storyCharts.b2.destroy();

    const sorted = [...d.brands].sort((a, b) => b.pct_diff - a.pct_diff);
    storyCharts.b2 = new ChartLib(canvas, {
      type: 'bar',
      data: {
        labels: sorted.map(b => b.manufacturer.toUpperCase()),
        datasets: [{
          label: 'Selisih harga dealer di pasar AS (%)',
          data: sorted.map(b => b.pct_diff),
          backgroundColor: '#1FAE6A',
          borderRadius: 6
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: ctx => `+${fmtPct(ctx.parsed.x)} lebih mahal di dealer AS`
            }
          }
        },
        scales: {
          x: {
            beginAtZero: true,
            ticks: { callback: v => '+' + v + '%' },
            title: { display: true, text: 'Selisih harga dealer terhadap perorangan di AS (%)' }
          }
        }
      }
    });
  } catch (err) {
    console.error('[Wawasan Pasar] Gagal memuat Bab 2:', err);
    hideChapter('bab-2', 'Gagal memuat data.');
  }
}

/* ---------- BAB 3: Cek Iklan Interaktif (4a, 4b, 4c) ---------- */
function populateCekBrands() {
  const mSel = document.getElementById('d_merk');
  const modSel = document.getElementById('d_model');
  if (!mSel || !modSel) return;
  const brands = Object.keys(MODELS);
  mSel.innerHTML = brands.map(b => `<option>${b}</option>`).join('');
  mSel.value = 'Toyota';
  const fillModels = () => {
    const list = MODELS[mSel.value] || ['Lainnya'];
    modSel.innerHTML = list.map(m => `<option>${m}</option>`).join('');
    if (mSel.value === 'Toyota' && list.includes('Camry')) modSel.value = 'Camry';
  };
  fillModels();
  mSel.addEventListener('change', fillModels);
}

function parseBuyPriceIdr() {
  const raw = Number(document.getElementById('d_harga_jt')?.value || 296);
  if (!Number.isFinite(raw) || raw <= 0) return 296000000;
  return raw < 20000 ? Math.round(raw * 1e6) : Math.round(raw);
}

function getCekPayload() {
  const advOpen = document.getElementById('advPanel')?.classList.contains('open');
  const sil = document.getElementById('d_silinder')?.value || '';
  const drv = document.getElementById('d_drive')?.value || '';
  const trn = document.getElementById('d_trans')?.value || '';
  const bbm = document.getElementById('d_bbm')?.value || '';
  const bdi = document.getElementById('d_bodi')?.value || '';
  const wrn = document.getElementById('d_warna')?.value || '';
  const riw = 'clean';

  const activeAdv = [];
  if (advOpen) {
    if (sil) activeAdv.push('cylinders');
    if (drv) activeAdv.push('drive');
    if (trn) activeAdv.push('transmission');
    if (bbm) activeAdv.push('fuel');
    if (bdi) activeAdv.push('body_type');
    if (wrn) activeAdv.push('paint_color');
  }

  return {
    manufacturer: document.getElementById('d_merk')?.value || 'Toyota',
    model: document.getElementById('d_model')?.value || 'Camry',
    year: Number(document.getElementById('d_tahun')?.value || 2019),
    odometer_km: Number(document.getElementById('d_km')?.value || 105000),
    buy_price_idr: parseBuyPriceIdr(),
    cylinders: advOpen && sil ? sil : 'auto',
    drive: advOpen && drv ? drv : 'fwd',
    transmission: advOpen && trn ? trn : 'Otomatis',
    fuel: advOpen && bbm ? bbm : 'Bensin',
    body_type: advOpen && bdi ? bdi : 'Sedan',
    paint_color: advOpen && wrn ? wrn : '',
    engine_cc: 1500,
    condition: 'Baik',
    accident: riw === 'accident' ? 'Ya' : 'Tidak',
    flood: riw === 'flood' ? 'Ya' : 'Tidak',
    active_adv: activeAdv
  };
}

function computeDefaultKmPerYear(year, km) {
  const age = Math.max(1, 2026 - Number(year || 2019));
  const raw = Math.round((Number(km || 105000) / age) / 1000) * 1000;
  return Math.min(30000, Math.max(5000, raw));
}

function render4a(pred, buyIdr) {
  const estIdr = toIDR(pred.estimate_usd);
  const lowIdr = toIDR(pred.low_usd);
  const highIdr = toIDR(pred.high_usd);
  const estJt = Math.round(estIdr / 1e6);
  const lowJt = Math.round(lowIdr / 1e6);
  const highJt = Math.round(highIdr / 1e6);
  const buyJt = Math.round(buyIdr / 1e6);

  document.getElementById('cekBigEst').textContent = fmtJt(estIdr);
  document.getElementById('cekLowVal').textContent = fmtJt(lowIdr);
  document.getElementById('cekMidVal').textContent = fmtJt(estIdr);
  document.getElementById('cekHighVal').textContent = fmtJt(highIdr);

  const agr = document.getElementById('cekAgreementBadge');
  agr.className = 'badge-pill ' + (pred.perkiraan_kurang_pasti ? 'warn' : 'ok');
  agr.textContent = pred.perkiraan_kurang_pasti ? 'Perkiraan kurang pasti' : 'Perkiraan stabil';

  const diffMidJt = Math.abs(buyJt - estJt);
  const diffMidPct = estJt > 0 ? Math.abs(buyJt - estJt) / estJt * 100 : 0;
  const diffHighJt = Math.max(1, buyJt - highJt);

  let verdict = '';
  if (buyIdr < lowIdr) {
    verdict = `Murah di luar kewajaran: Rp ${fmtNum(diffMidJt)} jt di bawah harga tengah. Periksa riwayat, dokumen, dan kondisi sebelum bayar DP.`;
  } else if (buyIdr > highIdr) {
    verdict = `Kemahalan: Rp ${fmtNum(diffHighJt)} jt di atas kisaran wajar. Layak ditawar.`;
  } else {
    verdict = `Wajar: harga iklan ada di kisaran 8 dari 10 mobil sejenis. Selisih dari harga tengah Rp ${fmtNum(diffMidJt)} jt (${fmtPct(diffMidPct)}).`;
  }

  const pctPin = posisiPinPct(buyIdr, lowIdr, highIdr);
  document.getElementById('cekVerdictText').textContent = verdict;
  document.getElementById('cekPin').style.left = pctPin + '%';
  document.getElementById('cekPinLbl').style.left = pctPin + '%';
}

async function render4b(expl, estUsd) {
  const ChartLib = await ensureChartJs();
  const canvas = document.getElementById('cekWaterfallChart');
  const notesEl = document.getElementById('cekFactorNotes');
  if (!expl) return;

  const baseJt = Math.round(toIDR(expl.base_usd) / 1e6);
  const targetJt = Math.round(toIDR(estUsd || expl.pred_usd) / 1e6);
  document.getElementById('cekBaseLine').textContent = `Mobil rata-rata di data: ${fmtJt(baseJt * 1e6)}`;

  let cum = baseJt;
  const labels = ['Mobil rata-rata'];
  const bars = [[0, baseJt]];
  const colors = ['#7A7F87'];
  const cumEnds = [baseJt];
  const listNotes = [];
  const stepRef = () => listNotes.length ? 'dari langkah sebelumnya' : 'dibanding mobil rata-rata di data';

  (expl.steps || []).forEach(st => {
    const dJt = Math.round(toIDR(st.impact_usd) / 1e6);
    if (Math.abs(dJt) < 1) return;
    labels.push(st.label);
    const next = cum + dJt;
    bars.push([Math.min(cum, next), Math.max(cum, next)]);
    colors.push(dJt >= 0 ? '#1FAE6A' : '#D93B41');
    const dir = dJt >= 0 ? 'naik' : 'turun';
    listNotes.push(`${st.label} ${dir} Rp ${fmtNum(Math.abs(dJt))} jt ${stepRef()}.`);
    cum = next;
    cumEnds.push(cum);
  });

  // Tutup selisih tepat ke targetJt agar total batang sama persis dengan harga tengah
  const closingJt = targetJt - cum;
  if (closingJt !== 0) {
    const closeLbl = expl.closing?.label || (expl.has_auto ? 'Data lain yang diisi otomatis' : 'Faktor lain');
    labels.push(closeLbl);
    const next = cum + closingJt;
    bars.push([Math.min(cum, next), Math.max(cum, next)]);
    colors.push(closingJt >= 0 ? '#68B984' : '#E2878A');
    const dir = closingJt >= 0 ? 'menambah' : 'mengurangi';
    listNotes.push(`${closeLbl} ${dir} Rp ${fmtNum(Math.abs(closingJt))} jt ${stepRef()}.`);
    cum = next;
    cumEnds.push(cum);
  }

  labels.push('Harga tengah');
  bars.push([0, targetJt]);
  colors.push('#1B1D21');
  cumEnds.push(targetJt);

  const connectorPlugin = {
    id: 'wfConnectors',
    afterDatasetsDraw(chart) {
      const barMeta = chart.getDatasetMeta(0);
      const ctx = chart.ctx;
      ctx.save();
      ctx.strokeStyle = '#9AA0A6';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      for (let i = 0; i < barMeta.data.length - 1; i++) {
        const from = barMeta.data[i];
        const to = barMeta.data[i + 1];
        const y = chart.scales.y.getPixelForValue(cumEnds[i]);
        ctx.beginPath();
        ctx.moveTo(from.x + from.width / 2, y);
        ctx.lineTo(to.x - to.width / 2, y);
        ctx.stroke();
      }
      ctx.restore();
    }
  };

  if (notesEl) {
    notesEl.innerHTML = listNotes.map(t => `<li>${t}</li>`).join('');
  }

  if (!ChartLib || !canvas) return;
  if (storyCharts.wf) storyCharts.wf.destroy();
  storyCharts.wf = new ChartLib(canvas, {
    type: 'bar',
    plugins: [connectorPlugin],
    data: {
      labels,
      datasets: [{
        data: bars,
        backgroundColor: colors,
        borderRadius: 6
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => {
              const raw = ctx.raw;
              const diff = raw[1] - raw[0];
              if (ctx.dataIndex === 0 || ctx.dataIndex === labels.length - 1) {
                return `Rp ${fmtNum(raw[1])} jt`;
              }
              return `Dampak: ${diff >= 0 ? '+' : ''}Rp ${fmtNum(diff)} jt`;
            }
          }
        }
      },
      scales: {
        y: {
          beginAtZero: true,
          ticks: { callback: v => 'Rp ' + fmtNum(v) + ' jt' }
        }
      }
    }
  });
}

async function render4c(resaleData) {
  const pts = resaleData?.points || [];
  if (!pts.length) return;

  const cardsEl = document.getElementById('cekResaleCards');
  if (cardsEl) {
    cardsEl.innerHTML = pts.map(p => {
      const yrLbl = p.offset_year === 0 ? 'Sekarang' : `${p.offset_year} tahun lagi`;
      const estIdr = toIDR(p.estimate_usd);
      const lowIdr = toIDR(p.low_usd);
      const highIdr = toIDR(p.high_usd);
      return `<div class="resale-card">
        <div class="rc-yr">${yrLbl}</div>
        <div class="rc-mid">${fmtJt(estIdr)}</div>
        <div class="rc-rng">Wajar ${fmtJt(lowIdr)} - ${fmtJt(highIdr)}</div>
      </div>`;
    }).join('');
  }

  const p0 = toIDR(pts[0].estimate_usd);
  const pLast = toIDR(pts[pts.length - 1].estimate_usd);
  const lossJt = Math.max(0, Math.round((p0 - pLast) / 1e6));
  const lossPct = p0 > 0 ? ((p0 - pLast) / p0) * 100 : 0;
  document.getElementById('cekResaleSummary').textContent =
    `Dalam 3 tahun, mobil ini kehilangan sekitar Rp ${fmtNum(lossJt)} jt (${fmtPct(lossPct)}).`;

  const ChartLib = await ensureChartJs();
  const canvas = document.getElementById('cekResaleChart');
  if (!ChartLib || !canvas) return;
  if (storyCharts.resale) storyCharts.resale.destroy();

  storyCharts.resale = new ChartLib(canvas, {
    type: 'line',
    data: {
      labels: pts.map(p => p.offset_year === 0 ? 'Sekarang' : `${p.offset_year} thn`),
      datasets: [
        {
          label: 'Batas atas',
          data: pts.map(p => Math.round(toIDR(p.high_usd) / 1e6)),
          borderColor: 'rgba(31,174,106,0.35)',
          borderDash: [4, 4],
          fill: '+1',
          backgroundColor: 'rgba(31,174,106,0.12)',
          pointRadius: 2
        },
        {
          label: 'Harga tengah',
          data: pts.map(p => Math.round(toIDR(p.estimate_usd) / 1e6)),
          borderColor: '#1B1D21',
          borderWidth: 2.5,
          tension: 0.25,
          fill: false
        },
        {
          label: 'Batas bawah',
          data: pts.map(p => Math.round(toIDR(p.low_usd) / 1e6)),
          borderColor: 'rgba(31,174,106,0.35)',
          borderDash: [4, 4],
          fill: false,
          pointRadius: 2
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: {
          beginAtZero: true,
          ticks: { callback: v => 'Rp ' + fmtNum(v) + ' jt' }
        }
      }
    }
  });
}

async function loadBab3Default() {
  try {
    const def = await fetch('/static/data/default_check.json?v=3.1').then(r => r.json());
    if (!def?.predict) return;
    render4a(def.predict, def.input?.buy_price_idr || 296000000);
    await render4b(def.explain, def.predict.estimate_usd);
    await render4c(def.resale);
  } catch (err) {
    console.error('[Wawasan Pasar] Gagal memuat contoh bawaan:', err);
  }
}

async function runLiveCheck(resaleOnly = false) {
  hasRunLiveCheck = true;
  const payload = getCekPayload();
  const kmSlider = document.getElementById('cekKmYrSlider');
  if (!resaleOnly && kmSlider) {
    const defKmYr = computeDefaultKmPerYear(payload.year, payload.odometer_km);
    kmSlider.value = String(defKmYr);
    document.getElementById('cekKmYrLbl').textContent = `${fmtNum(defKmYr)} km/thn`;
  }
  const kmPerYear = Number(kmSlider?.value || 15000);
  const hashKey = JSON.stringify({ ...payload, buy_price_idr: 0 });

  const vBox = document.getElementById('cekVerdictBox');
  const wBox = document.getElementById('cekWaterfallBox');
  const rBox = document.getElementById('cekResaleBox');

  if (!resaleOnly) {
    vBox?.classList.add('is-loading');
    wBox?.classList.add('is-loading');
  }
  rBox?.classList.add('is-loading');

  try {
    if (!resaleOnly) {
      let pred = storyCache.api.get('p:' + hashKey);
      if (!pred) {
        const rp = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        pred = await rp.json();
        if (rp.ok) storyCache.api.set('p:' + hashKey, pred);
      }
      render4a(pred, payload.buy_price_idr);
      vBox?.classList.remove('is-loading');

      let expl = storyCache.api.get('e:' + hashKey);
      if (!expl) {
        const re = await fetch('/api/explain', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        expl = await re.json();
        if (re.ok) storyCache.api.set('e:' + hashKey, expl);
      }
      await render4b(expl, pred.estimate_usd);
      wBox?.classList.remove('is-loading');
    }

    const rKey = 'r:' + hashKey + ':' + kmPerYear;
    let res = storyCache.api.get(rKey);
    if (!res) {
      const rr = await fetch('/api/resale', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...payload, km_per_year: kmPerYear })
      });
      res = await rr.json();
      if (rr.ok) storyCache.api.set(rKey, res);
    }
    await render4c(res);
  } catch (err) {
    console.error('[Wawasan Pasar] Gagal memeriksa iklan:', err);
  } finally {
    vBox?.classList.remove('is-loading');
    wBox?.classList.remove('is-loading');
    rBox?.classList.remove('is-loading');
  }
}

async function initWawasanPasar() {
  populateCekBrands();
  try {
    const meta = await fetch('/api/meta').then(r => r.json());
    storyCache.meta = meta;
    UNIT.usdToIdr = meta.usd_to_idr || 16000;
    UNIT.mileToKm = meta.mile_to_km || 1.60934;
    const rateTxt = `Data iklan AS, kurs Rp ${fmtNum(UNIT.usdToIdr)}/USD`;
    document.getElementById('storyMetaChip').textContent = rateTxt;
    document.getElementById('cekSourceChip').textContent = `Data pasar AS, kurs Rp ${fmtNum(UNIT.usdToIdr)}/USD`;
  } catch (e) {}

  document.getElementById('btnToggleAdv')?.addEventListener('click', () => {
    document.getElementById('advPanel')?.classList.toggle('open');
  });

  const hargaIn = document.getElementById('d_harga_jt');
  hargaIn?.addEventListener('input', () => {
    const idr = parseBuyPriceIdr();
    document.getElementById('d_harga_preview').textContent = fmtJt(idr);
  });

  document.getElementById('cekForm')?.addEventListener('submit', e => {
    e.preventDefault();
    runLiveCheck(false);
  });

  document.getElementById('b1SegSel')?.addEventListener('change', updateBab1Km);
  document.getElementById('b1KmSlider')?.addEventListener('input', updateBab1Km);

  document.getElementById('cekKmYrSlider')?.addEventListener('input', e => {
    document.getElementById('cekKmYrLbl').textContent = `${fmtNum(e.target.value)} km/thn`;
  });
  document.getElementById('cekKmYrSlider')?.addEventListener('change', () => {
    runLiveCheck(true);
  });

  const loaded = new Set();
  const obs = new IntersectionObserver(entries => {
    entries.forEach(ent => {
      if (!ent.isIntersecting) return;
      const ch = ent.target.dataset.chapter;
      if (loaded.has(ch)) return;
      loaded.add(ch);
      obs.unobserve(ent.target);
      if (ch === 'bab1') loadBab1();
      if (ch === 'bab2') loadBab2();
      if (ch === 'bab3' && !hasRunLiveCheck) loadBab3Default();
    });
  }, { threshold: 0.08 });

  document.querySelectorAll('#wawasan-pasar [data-chapter]').forEach(el => obs.observe(el));

  const h = window.location.hash.replace('#', '');
  if (h === 'dashboard') {
    jumpToAnchor('wawasan-pasar');
  } else if (['wawasan-pasar', 'bab-1', 'bab-2', 'cek-iklan'].includes(h)) {
    jumpToAnchor(h);
  }
}

renderRiwayat();

initWawasanPasar();