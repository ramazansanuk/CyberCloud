'use strict'
const D = JSON.parse(document.getElementById('veri').textContent)
const $ = id => document.getElementById(id)
const icons = {
  home: 'M3 10 12 3l9 7v11h-6v-8H9v8H3Z', data: 'M3 20v-6m6 6V8m6 12V3m6 17V10',
  layers: 'm2 7 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5',
  cpu: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  compare: 'M12 3v18m-5 0h10M3 6h18M6 6l-4 9h8ZM18 6l-4 9h8ZM2 15q4 5 8 0m4 0q4 5 8 0',
  alert: 'M10 4q2-3 4 0l8 14q1 3-2 3H4q-3 0-2-3ZM12 9v5m0 3v.1',
  flask: 'M8 3h8M10 3v6L3 20q0 1 2 1h14q2 0 2-1L14 9V3m-8 12h12',
  lock: 'M5 10h14v11H5ZM8 10V7a4 4 0 0 1 8 0v3m-4 5v2',
  download: 'M12 3v12m-5-5 5 5 5-5M3 15v5h18v-5',
  db: 'M4 6a8 3 0 1 0 16 0A8 3 0 1 0 4 6Zm0 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0',
  file: 'M5 3h9l5 5v13H5ZM14 3v6h5M9 12h6m-6 4h4',
  check: 'm5 12 4 4L19 6', next: 'm9 5 7 7-7 7', down: 'm5 9 7 7 7-7', close: 'M5 5l14 14M5 19 19 5',
  win: 'M6 3h12v5q0 7-6 7T6 8ZM6 5H2q0 7 5 7m11-7h4q0 7-5 7M12 15v6m-5 0h10',
  tree: 'M9 3h6v5H9zM3 16h6v5H3zM15 16h6v5h-6zM12 8v4m-6 4v-4h12v4',
  curve: 'M3 19C16 19 8 5 21 5', info: 'M12 21a9 9 0 1 1 0-18 9 9 0 1 1 0 18m0-10v5m0-9v.2',
  x: 'M7 7l10 10M7 17 17 7',
  grid: 'M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z', search: 'M11 18a7 7 0 1 1 0-14 7 7 0 1 1 0 14m5-2 5 5',
  edit: 'M4 20h4L20 8l-4-4L4 16Z', up: 'M12 16V4m-5 5 5-5 5 5M4 15v5h16v-5', flag: 'M5 21V4h13l-3 5 3 5H5', copy: 'M8 8h12v12H8zM4 16V4h12'
}
const icon = (name, n = 19) => `<svg width="${n}" height="${n}" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="${name === 'check' ? 3 : 1.8}" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${icons[name]}"/></svg>`
const ARAC = { basla: ['Başlangıç', 'grid'], olaylar: ['Olaylara göz at', 'search'], dene: ['Bir olay dene', 'edit'], sor: ['Modellere sor', 'compare'] }
const pages = { ...ARAC, genel: ['Genel bakış', 'home'], veri: ['Veri analizi', 'data'], oznitelik: ['Öznitelikler', 'layers'], modeller: ['Modeller', 'cpu'], karsilastirma: ['Karşılaştırma', 'compare'], hata: ['Hata analizi', 'alert'], final: ['Final testi', 'flask'] }
const METRIK = { pr_auc: 'PR-AUC', f1: 'F1', recall: 'Duyarlılık', precision: 'Kesinlik' }
const MODEL_ICON = { lr: 'curve', nb: 'data', rf: 'tree', et: 'tree', dt: 'tree', knn: 'layers', hgb: 'layers', adaboost: 'layers', kukla: 'cpu' }

const adH = m => esc(m.ad).replace('GradientBoosting', 'Gradient&shy;Boosting')
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]))
const ok = v => typeof v === 'number' && Number.isFinite(v)
const YOK = 'Veri yok'
const na = (t = YOK) => `<span class="na">${esc(t)}</span>`
const sayiT = (n, d = 4) => ok(n) ? n.toLocaleString('tr-TR', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−') : YOK
const tamT = n => ok(n) ? Math.round(n).toLocaleString('tr-TR') : YOK
const yuzdeT = (x, d = 1) => ok(x) ? '%' + (x * 100).toLocaleString('tr-TR', { minimumFractionDigits: d, maximumFractionDigits: d }) : YOK
const h = t => t === YOK ? na() : esc(t)
const fmt = (n, d = 4) => h(sayiT(n, d)), num = n => h(tamT(n)), pct = (x, d = 1) => h(yuzdeT(x, d))
const msT = o => o && ok(o.ort) ? `${sayiT(o.ort)} ± ${ok(o.ss) ? sayiT(o.ss) : '—'}` : YOK
const ms = o => o && ok(o.ort) ? `${fmt(o.ort)}<span class="pm"> ± ${ok(o.ss) ? fmt(o.ss) : '—'}</span>` : na()
const motion = () => !matchMedia('(prefers-reduced-motion: reduce)').matches

const V = D.veri || {}
const ADAYLAR = D.modeller || []
const KUKLA = D.kukla
const TUM = KUKLA ? [...ADAYLAR, KUKLA] : [...ADAYLAR]
const T = D.test || { durum: 'bekliyor', dosyalar: {}, eksik: [], kontroller: [] }
const TEST_OK = T.durum === 'gecerli' && T.sonuc
const byId = id => TUM.find(m => m.id === id)
const ad = id => byId(id)?.ad || id
const val = (m, k) => (m && m[k] && ok(m[k].ort)) ? m[k].ort : null
const SECILEN_ID = D.ekip?.secilen || null
const SECILEN = byId(SECILEN_ID)
function lider(k) {
  let best = null
  for (const m of ADAYLAR) if (ok(val(m, k)) && (!best || val(m, k) > val(best, k))) best = m
  return best
}
function farkT(m, k) {
  const L = lider(k)
  if (!L || !ok(val(m, k))) return '—'
  return m === L ? 'Lider' : '−' + sayiT(val(L, k) - val(m, k))
}

const ANAHTAR = 'cybercloud-panel-v1'
const S = { sayfa: 'basla', metrik: 'pr_auc', uye: 'Tümü', yon: 'azalan', hata: SECILEN_ID || ADAYLAR[0]?.id, onem: null }
try { Object.assign(S, JSON.parse(sessionStorage.getItem(ANAHTAR) || '{}')) } catch (e) { }
if (!pages[S.sayfa]) S.sayfa = 'basla'
if (!METRIK[S.metrik]) S.metrik = 'pr_auc'
if (!['Tümü', 'Ecenur', 'Ramazan'].includes(S.uye)) S.uye = 'Tümü'
if (!['azalan', 'artan'].includes(S.yon)) S.yon = 'azalan'
if (!byId(S.hata) || S.hata === 'kukla') S.hata = SECILEN_ID || ADAYLAR[0]?.id
const ONEMLI = ADAYLAR.filter(m => m.onem && m.onem.tek && m.onem.tek.length)
if (!ONEMLI.some(m => m.id === S.onem)) S.onem = (ONEMLI.find(m => m.id === 'hgb') || ONEMLI[0])?.id || null
const hashSayfa = location.hash.slice(1)
if (pages[hashSayfa]) S.sayfa = hashSayfa
const kaydet = () => { try { sessionStorage.setItem(ANAHTAR, JSON.stringify(S)) } catch (e) { } }

const link = (p, s) => `<a class="link" href="#${p}" data-page="${p}">${esc(s)}</a>`
const intro = (t, d) => `<div class="intro"><h1>${esc(t)}</h1><p>${d}</p></div>`
const picker = (id, title, options, current) => `<div class="picker"><select id="${id}" aria-label="${esc(title)}">${Object.entries(options).map(([v, n]) => `<option value="${esc(v)}" ${current === v ? 'selected' : ''}>${esc(n)}</option>`).join('')}</select>${icon('down', 16)}</div>`
const item = (t, v) => `<div class="between item"><span>${t}</span><b>${v}</b></div>`
const yildiz = m => m.id === SECILEN_ID ? ' <em class="star">Ekip tercihi</em>' : ''

function banners() {
  let out = ''
  const sorun = (D.dosyalar || []).filter(f => f.durum !== 'var')
  const uyari = [...(D.uyarilar || []), ...sorun.map(f => `${f.yol}: ${f.durum === 'yok' ? 'bulunamadı' : 'okunamadı'}${f.hata ? ' (' + f.hata + ')' : ''}`)]
  if (uyari.length) out += `<div class="banner uyari" role="alert">${icon('alert', 18)}<div><b>Bazı kaynaklar eksik veya hatalı.</b> İlgili alanlar “Veri yok” olarak gösterilir.<br>${uyari.map(esc).join('<br>')}</div></div>`
  return out
}

function kpis() {
  const az = ok(V.ham_kayit) && ok(V.tekil_kayit) ? 1 - V.tekil_kayit / V.ham_kayit : null
  const pay = x => ok(x) && ok(V.tekil_kayit) ? x / V.tekil_kayit : null
  const kart = [
    ['db', 'Ham kayıt', V.ham_kayit, ok(V.sunucu) ? `${V.sunucu} sunucu, 3 BETH dosyası` : YOK],
    ['file', 'Tekil kayıt', V.tekil_kayit, ok(az) ? `${yuzdeT(az)} azalma` : YOK],
    ['cpu', 'Eğitim', V.egitim_kayit, ok(pay(V.egitim_kayit)) ? `Tekil verideki payı ${yuzdeT(pay(V.egitim_kayit))}` : YOK],
    ['flask', 'Final testi için ayrılan', V.test_kayit, ok(pay(V.test_kayit)) ? `Payı ${yuzdeT(pay(V.test_kayit))}${TEST_OK ? '' : ' · test sonucu değil'}` : YOK]
  ]
  return `<div class="numbers">${kart.map(([i, t, n, c]) => `<div class="kpi"><div class="iconbox">${icon(i, 24)}</div><div><span class="label">${esc(t)}</span><strong ${ok(n) ? `data-count="${n}"` : ''}>${num(n)}</strong><small>${h(c)}</small></div></div>`).join('')}</div>`
}

function balance(tur) {
  const s = { ham: [V.ham_kayit, V.ham_supheli, 'Ham veride sınıf dağılımı', '3 BETH dosyası birlikte'], tekil: [V.tekil_kayit, V.tekil_supheli, 'Tekil kayıtlarda sınıf dağılımı', 'Tekilleştirme sonrası ana tablo'], egitim: [V.egitim_kayit, V.egitim_supheli, 'Eğitim kümesinde sınıf dağılımı', 'Modellerin gördüğü tek bölüm'] }[tur]
  const [all, sus, baslik, alt] = s
  if (!ok(all) || !ok(sus)) return `<section class="panel balance"><div><h3>${baslik}</h3><small>${alt}</small></div>${na()}</section>`
  const r = sus / all
  return `<section class="panel balance"><div><h3>${baslik}</h3><small>${num(all)} olay · ${alt} · etiket: <code>sus</code></small></div><div class="bar" aria-hidden="true"><i style="width:${100 * (1 - r)}%"></i><i></i></div><div class="legend"><span>Normal <b>${pct(1 - r)}</b> (${num(all - sus)})</span><span>Şüpheli <b>${pct(r)}</b> (${num(sus)})</span></div></section>`
}

function steps() {
  const t = T.durum
  const list = [
    ['Veri hazırlığı', ok(V.tekil_kayit) ? `${tamT(V.tekil_kayit)} tekil kayıt` : YOK, 'done'],
    ['Öznitelik seçimi', '12 girdi · L1 (Ecenur) ve MI (Ramazan)', 'done'],
    ['Çapraz doğrulama', '5 ortak kat · StratifiedGroupKFold', 'done'],
    ['Model seçimi', SECILEN ? `Ekip tercihi: ${SECILEN.ad}` : 'Ekip seçim kaydı yok', SECILEN ? 'done' : 'now'],
    ['Final testi', t === 'gecerli' ? 'İki test dosyası doğrulandı' : t === 'gecersiz' ? 'Test dosyaları tutarsız' : 'İki üyenin test dosyası bekleniyor', t === 'gecerli' ? 'done' : t === 'gecersiz' ? 'fail' : 'now']
  ]
  return `<section class="panel column"><h2>Analiz aşamaları</h2><div class="steps">${list.map(([b, d, c]) => `<div class="step ${c}"><i>${c === 'done' ? icon('check', 16) : c === 'fail' ? icon('x', 14) : ''}</i><div><b>${esc(b)}</b><small>${h(d)}</small></div></div>`).join('')}</div>${S.sayfa === 'final' ? '' : `<div class="foot">${link('final', 'Test koşullarını incele')}</div>`}</section>`
}

function sirala(list, k, yon) {
  const a = list.filter(m => ok(val(m, k))).sort((x, y) => val(y, k) - val(x, k))
  if (yon === 'artan') a.reverse()
  return [...a, ...list.filter(m => !ok(val(m, k)))]
}
function rankPanel(full) {
  const sec = full ? picker('uye', 'Üye filtresi', { 'Tümü': 'Tüm ekip', Ecenur: 'Ecenur', Ramazan: 'Ramazan' }, S.uye) + picker('yon', 'Sıralama yönü', { azalan: 'Yüksekten düşüğe', artan: 'Düşükten yükseğe' }, S.yon) : ''
  return `<section class="panel column"><div class="between cardhead"><div><h2>${full ? 'Tüm sonuçlar' : 'Model karşılaştırması'}</h2><small class="caption">${full ? 'Sekiz aday ve ortak kukla model · ' : 'İlk beş model · '}5 katlı çapraz doğrulama, ortalama ± örnek SS</small></div><div class="flex">${sec}${picker('metrik', 'Sıralama ölçütü', METRIK, S.metrik)}</div></div><div id="rank" class="ranking" aria-live="polite"></div><div class="foot"><small id="diffNote"></small>${full ? '' : link('karsilastirma', 'Karşılaştırmayı aç')}</div></section>`
}
function rank() {
  const box = $('rank'); if (!box) return
  const full = S.sayfa === 'karsilastirma', k = S.metrik, other = k === 'pr_auc' ? 'f1' : 'pr_auc', wide = full ? ' wide' : ''
  const L = lider(k)
  $('diffNote').innerHTML = L ? `Fark, sekiz aday içinde en yüksek ${METRIK[k]} ortalamasına sahip <b>${esc(L.ad)}</b> modeline göredir (yuvarlanmamış değerlerle). ${k === 'pr_auc' ? 'PR-AUC eşik kullanmaz.' : METRIK[k] + ', her katta iç doğrulamayla seçilen eşikte hesaplandı.'}` : 'Lider hesaplanamadı: ölçüm yok.'
  const once = Object.fromEntries([...box.querySelectorAll('button')].map(b => [b.dataset.model, b.getBoundingClientRect().top]))
  let list = full ? TUM.filter(m => S.uye === 'Tümü' || m.uye === S.uye || m.id === 'kukla') : ADAYLAR
  list = sirala(list, k, full ? S.yon : 'azalan')
  if (!full) list = list.slice(0, 5)
  if (!list.length) { box.innerHTML = `<p>${na('Gösterilecek model kaydı yok')}</p>`; return }
  box.innerHTML = `<div class="row hd${wide}"><span>Model</span>${full ? '<span class="owner">Üye</span><span class="method">Seçim</span>' : ''}<span class="blue">${METRIK[k]}</span><span>${METRIK[other]}</span><span class="gap">Fark</span><span></span></div>` +
    list.map(m => `<button data-model="${esc(m.id)}" class="row${wide} ${m === L ? 'first' : ''} ${m.id === 'kukla' ? 'dummy' : ''}"><span>${icon(m === L ? 'win' : MODEL_ICON[m.id] || 'layers', 18)}<span>${adH(m)}${yildiz(m)}</span></span>${full ? `<span class="owner">${esc(m.uye)}</span><span class="method">${h(m.secim || '—')}</span>` : ''}<span>${full ? ms(m[k]) : fmt(val(m, k))}</span><span>${fmt(val(m, other))}</span><span class="gap">${h(m.id === 'kukla' && !ok(val(m, k)) ? '—' : farkT(m, k))}</span>${icon('next', 14)}</button>`).join('')
  if (motion()) for (const b of box.querySelectorAll('button')) {
    const o = once[b.dataset.model]
    b.animate([{ transform: `translateY(${o ? Math.sign(o - b.getBoundingClientRect().top) * 6 : 4}px)`, opacity: .4 }, { transform: 'none', opacity: 1 }], { duration: 300, easing: 'ease-out' })
  }
  const g = $('grafik'); if (g) g.innerHTML = grafik()
  const lc = $('liderKart'); if (lc) lc.innerHTML = liderKart()
}

function grafik() {
  const k = S.metrik
  const list = sirala(ADAYLAR.filter(m => S.uye === 'Tümü' || m.uye === S.uye), k, 'azalan').filter(m => ok(val(m, k)))
  if (!list.length) return na('Grafik için ölçüm yok')
  const sd = m => ok(m[k].ss) ? m[k].ss : 0
  const lo = Math.min(...list.map(m => val(m, k) - sd(m))), hi = Math.max(...list.map(m => val(m, k) + sd(m)))
  const pad = (hi - lo) * .1 || .01, a = lo - pad, b = hi + pad
  const x = v => ((v - a) / (b - a) * 100).toFixed(2) + '%'
  const w = (u, v) => ((v - u) / (b - a) * 100).toFixed(2) + '%'
  const ld = lider(k)
  const band = ld && ok(ld[k].ss) ? `<i class="band" style="left:${x(val(ld, k) - ld[k].ss)};width:${w(val(ld, k) - ld[k].ss, val(ld, k))}"></i>` : ''
  return `<div class="ebar" role="img" aria-label="${METRIK[k]}: ortalama ve bir standart sapma aralığı">${list.map(m => { const v = val(m, k), c = m.uye === 'Ecenur' ? '#075af5' : '#0ea887'; return `<div class="er"><span class="el">${esc(m.ad)}</span><div class="et">${band}<i class="wh" style="--c:${c};left:${x(v - sd(m))};width:${w(v - sd(m), v + sd(m))}"></i><i class="dot${m.id === SECILEN_ID ? ' sec' : ''}" style="--c:${c};left:${x(v)}" title="${esc(m.ad)}: ${sayiT(v)} ± ${sayiT(m[k].ss)}"></i></div></div>` }).join('')}
  <div class="er ax"><span></span><div class="et">${[0, .25, .5, .75, 1].map(t => `<span style="left:${t * 100}%">${sayiT(a + t * (b - a), 3)}</span>`).join('')}</div></div></div>
  <div class="legend" style="margin-top:10px"><span style="--c:#075af5">Ecenur</span><span style="--c:#0ea887">Ramazan</span><small>Mavi bant: liderin bir SS aralığı · içi boş daire: ekip tercihi · kukla model ölçek dışında (${fmt(val(KUKLA, k))})</small></div>`
}

function liderKart() {
  const L = lider(S.metrik)
  return `<div class="flex blue">${icon('win')} Seçili ölçütün lideri · ${METRIK[S.metrik]}</div><h2>${L ? `${esc(L.ad)} · ${fmt(val(L, S.metrik))}` : na()}</h2><small>${L ? `${esc(L.uye)} · ${esc(L.secim || '')}. ` : ''}Ekran filtresinden bağımsız, sekiz aday üzerinden.</small>`
}

function not(m) {
  if (m.id === 'kukla') return 'Her olaya en sık görülen sınıfı, yani normal etiketini verir. Hiç şüpheli olay yakalayamadığı için F1, duyarlılık ve kesinlik sıfırdır; PR-AUC şüpheli olay oranına eşittir.'
  const parca = []
  if (lider('pr_auc') === m) parca.push('Sekiz aday içinde en yüksek ortalama PR-AUC bu modelde.')
  if (m.id === SECILEN_ID) {
    const z = D.zamanlama
    parca.push('Ekip protokolünün (§2.3) tercihi.' + (z && z.et && z.rf ? ` Aynı bilgisayarda (${esc(z.makine || 'tek makine')}) ölçülen kat başına ortalama eğitim süresi ET için ${sayiT(z.et.ort, 3)} sn, RF için ${sayiT(z.rf.ort, 3)} sn.` : ''))
  }
  parca.push(m.secim === 'Tümü' ? 'Öznitelik seçimi uygulanmadı; dönüştürülmüş tüm sütunlar kullanıldı.' : 'Öznitelikler her katta yalnızca eğitim bölümünden seçildi.')
  parca.push('Karar eşiği eğitim kümesindeki kat dışı tahminlerde F1’i en yükseğe çıkaran değerdir.')
  return parca.join(' ')
}
function showModel(id) {
  const m = byId(id); if (!m) return
  const k = S.metrik, kukla = m.id === 'kukla'
  const katlar = (m.katlar || []).length ? `<details><summary>Beş katın değerleri</summary><div class="scroll"><table class="tbl"><tr><th>Kat</th><th>PR-AUC</th><th>F1</th><th>Duyarlılık</th><th>Kesinlik</th>${kukla ? '' : '<th>Eşik</th>'}</tr>${m.katlar.map(f => `<tr><td>${num(f.kat)}</td><td>${fmt(f.pr_auc)}</td><td>${fmt(f.f1)}</td><td>${fmt(f.recall)}</td><td>${fmt(f.precision)}</td>${kukla ? '' : `<td>${fmt(f.esik, 4)}</td>`}</tr>`).join('')}</table></div></details>` : ''
  const ayar = m.ayarlar && Object.keys(m.ayarlar).length ? `<details><summary>Model ayarları</summary><pre>${esc(JSON.stringify(m.ayarlar, null, 2))}</pre>${m.on_isleme ? `<small style="margin-top:8px">Ön işleme: ${esc(m.on_isleme)}</small>` : ''}</details>` : ''
  $('content').innerHTML = `<span class="tag">${esc(m.uye)}</span><h2 id="dt">${esc(m.ad)}</h2><small>${esc(m.sinif || '')} · 5 katlı çapraz doğrulama</small>
  <div class="two"><div><small>PR-AUC</small><b class="big">${fmt(val(m, 'pr_auc'))}</b><small>± ${fmt(m.pr_auc?.ss)}</small></div><div><small>F1 (seçilen eşik)</small><b class="big">${fmt(val(m, 'f1'))}</b><small>± ${fmt(m.f1?.ss)}</small></div></div>
  ${kukla ? '' : item('Öznitelik seçimi', h(m.secim || YOK))}${kukla ? '' : item('Girdi / sütun', `${num(m.girdi)} / ${num(m.sutun)}`)}
  ${item('Karar eşiği', fmt(m.esik, 6))}${item('Duyarlılık', ms(m.recall))}${item('Kesinlik', ms(m.precision))}
  ${kukla ? '' : item(`Liderle ${METRIK[k]} farkı`, h(farkT(m, k)))}
  ${kukla ? '' : item('Eğitim − ÇD PR-AUC', fmt(m.asiri_uyum))}
  ${kukla ? '' : item('Eğitim süresi (kendi bilgisayarında, kat başına)', ok(m.sure) ? `${sayiT(m.sure, 3)} sn` : na())}
  ${ayar}${katlar}
  <p class="notes">${not(m)}${kukla ? '' : ' Süreler farklı bilgisayarlarda ölçüldüğü için modeller arasında hız sıralaması yapılmaz.'}</p>
  <button class="primary" id="back">${S.sayfa === 'karsilastirma' ? 'Tabloya dön' : 'Karşılaştırmayı aç'}</button>`
  $('detail').showModal()
}

function genel() { return $('hero').innerHTML + kpis() + balance('egitim') + `<div class="lower">${rankPanel(false)}${steps()}</div>` }

function veriSayfa() {
  const f = V.ham_dosyalar || {}
  const sira = ['training', 'validation', 'testing'].filter(k => f[k])
  const tablo = sira.length ? `<div class="scroll"><table class="tbl"><tr><th>BETH dosyası</th><th>Kayıt</th><th>Sunucu</th><th>Şüpheli (sus)</th><th>Saldırı (evil)</th></tr>${sira.map(k => `<tr><td>${esc(k)}</td><td>${num(f[k].rows)}</td><td>${num(f[k].hosts)}</td><td>${num(f[k].sus)}</td><td>${num(f[k].evil)}</td></tr>`).join('')}<tr class="sel"><td>Toplam</td><td>${num(V.ham_kayit)}</td><td>${num(V.sunucu)}</td><td>${num(V.ham_supheli)}</td><td>${num(V.ham_evil)}</td></tr></table></div>` : na()
  const az = ok(V.ham_kayit) && ok(V.tekil_kayit) ? V.ham_kayit - V.tekil_kayit : null
  const g = D.gorulme
  const ayrim = D.ayrim || {}
  const izDurum = !ayrim.izi ? na('Ayrım dosyası bulunamadı') : ayrim.izi === ayrim.beklenen ? `<code>${esc(ayrim.izi.slice(0, 12))}…</code> · beklenen özetle aynı` : `<b style="color:var(--red)">Beklenen özetten farklı</b>`
  return intro('Veri analizi', 'BETH veri seti · ham kayıtlardan eğitim kümesine') + kpis() + balance('ham') + balance('tekil') + balance('egitim') +
    `<section class="panel stack"><h2>Ham dosyalar</h2>${tablo}<small>Kaynak: <code>results/data_audit.json</code>. Eksik hücre: ${num(V.eksik_hucre)}.</small></section>
    <div class="two"><section class="panel"><h2>Tekilleştirme neyi değiştirdi?</h2><p>14 sütun ve <code>sus</code> etiketi aynı olan kayıtlardan biri bırakıldı. Satır sayısı ${num(az)} azaldı (${pct(ok(az) ? az / V.ham_kayit : null)}). Etiketleri çelişen ${num(V.cakisan_grup)} grupta (${num(V.cakisan_satir)} ham satır) iki etiket de korundu.</p></section>
    <section class="panel"><h2>Şüpheli etiketi ne anlama geliyor?</h2><p><code>sus</code> etiketi olağan dışı süreç etkinliğini işaretler; kesin saldırı anlamına gelmez. Ham veride şüpheli kayıt sayısı ${num(V.ham_supheli)}, bunlardan saldırı (<code>evil</code>) etiketli olanlar ${num(V.ham_evil)}. Şüpheli olmadan saldırı etiketi taşıyan kayıt sayısı ${num(V.evil_sus_olmadan)}.</p></section></div>
    <div class="two"><section class="panel"><h2>Sınıf dengesi neden önemli?</h2><p>Eğitimde yaklaşık her 10 olaydan biri şüpheli. Her olaya “normal” diyen kukla model hiç şüpheli olay yakalayamaz (F1 = ${fmt(val(KUKLA, 'f1'))}); PR-AUC değeri şüpheli oranına eşit kalır (${fmt(val(KUKLA, 'pr_auc'))}). Bu yüzden birincil ölçüt PR-AUC.</p></section>
    <section class="panel"><h2>Grup ayrımı</h2><p>12 girdi ile süreç kimliklerinden oluşan 14 sütunda aynı değerleri taşıyan kayıtlar bir grup sayıldı (${num(V.grup)} grup). Bir grup hem eğitimde hem testte bulunmaz. Eğitim kümesi 5 ortak kata ayrıldı ve sekiz model aynı katları kullandı.</p><small>Ayrım dosyası: ${izDurum}</small></section></div>
    <section class="panel stack"><h2>Eğitimde görülmüş ve görülmemiş girdiler</h2>${g ? `<p>Çapraz doğrulamadaki ${num(g.toplam)} doğrulama satırından ${num(g.gorulmus)} tanesinin (${pct(g.gorulmus / g.toplam)}) 12 girdisi, eğitim katında da aynen vardı. Görülmüş satırlarda şüpheli oranı ${pct(g.gorulmus_supheli_orani)}, görülmemiş ${num(g.gorulmemis)} satırda ${pct(g.gorulmemis_supheli_orani)}.</p><small>Test için ayrılan ${num(V.test_kayit)} kaydın sonuçları bu sayfada yer almıyor.</small>` : na()}${link('oznitelik', 'Öznitelikleri incele')}</section>`
}

function oznitelikSayfa() {
  const o = D.ozellik || {}
  const chips = (list, off = []) => `<div class="chips">${(list || []).map(c => `<span class="${off.includes(c) ? 'off' : ''}">${esc(c)}</span>`).join('')}</div>`
  const yon = (b, cls, baslik, x, ek) => `<section class="panel ${cls}"><h2>${baslik}</h2>${x ? `<strong class="big">${num(x.girdi)} girdi · ${num(x.sutun)} sütun</strong><p>${ek}</p><small>Dışarıda kalan girdi: ${x.disarida && x.disarida.length ? x.disarida.map(c => `<code>${esc(c)}</code>`).join(', ') : 'yok'}</small>` : na()}</section>`
  const satir = o.girdiler && o.l1 && o.mi && o.l1.sayilar && o.mi.sayilar ? o.girdiler.map(c => `<tr><td>${esc(c)}</td><td>${num(o.l1.sayilar[c])}</td><td>${num(o.mi.sayilar[c])}</td></tr>`).join('') : ''
  const kars = ADAYLAR.map(m => {
    const ece = m.uye === 'Ecenur', e = (o.ece_tumu || {})[m.id]
    const yildizli = o.ece_tumu_tam ? '' : ' <span class="pm">*</span>'
    const tum = ece ? (e ? esc(e.tumu).replace(/ ± (.*)$/, '<span class="pm"> ± $1</span>') + yildizli : na()) : ms(m.varyant?.tumu)
    const sec = ece ? ms(m.pr_auc) : ms(m.varyant?.mi)
    const fk = ece ? (e ? esc(e.fark) + yildizli : na()) : (ok(m.varyant?.mi?.ort) && ok(m.varyant?.tumu?.ort) ? h((m.varyant.mi.ort - m.varyant.tumu.ort >= 0 ? '+' : '−') + sayiT(Math.abs(m.varyant.mi.ort - m.varyant.tumu.ort))) : na())
    return `<tr class="${m.id === SECILEN_ID ? 'sel' : ''}"><td>${esc(m.ad)}</td><td>${esc(m.uye)}</td><td>${ece ? 'L1' : 'MI'}</td><td>${tum}</td><td>${sec}</td><td>${fk}</td><td>${h(m.secim || YOK)}</td></tr>`
  }).join('')
  const om = byId(S.onem)
  const onem = om && om.onem ? (() => {
    const top = om.onem.tek.slice(0, 5), max = Math.max(...top.map(t => t.ort || 0)) || 1
    const bir = (om.onem.birlesik || [])[0]
    return `<div class="imp">${top.map(t => `<div><span>${esc(t.ad)}</span><span class="thin"><i style="width:${Math.max(0, (t.ort || 0) / max * 100)}%"></i></span><b>${fmt(t.ort, 3)}<span class="pm"> ± ${fmt(t.ss, 3)}</span></b></div>`).join('')}</div><small>Değer: girdi karıştırıldığında kat dışı PR-AUC’deki ortalama düşüş (${num(om.onem.tekrar)} tekrar). ${bir ? `Birlikte karıştırılan bloklarda en büyük düşüş ${esc(bir.ad)} (${bir.girdiler.map(esc).join(' + ')}): ${fmt(bir.ort, 3)}.` : ''}</small>`
  })() : na('Kayıtlı öznitelik önemi yok')
  return intro('Öznitelikler', 'Gruplama için 14 sütun, modeller için 12 ham girdi ve eğitim içinde yapılan seçim') +
    `<div class="three"><section class="panel"><h2>14 sütun</h2><p>Tekilleştirme ve grup ayrımı bu sütunlarla yapıldı. Süreç kimlikleri model girdisi değildir.</p>${chips(o.on14, o.surec || [])}</section>
    <section class="panel"><h2>12 model girdisi</h2><small>Kategorik</small>${chips(o.kategorik)}<small>Sayısal</small>${chips(o.sayisal)}<small>İkili</small>${chips(o.ikili)}</section>
    <section class="panel tint"><h2>Dönüşüm</h2><strong class="big">12 girdi → ${num(o.tumu_sutun)} sütun</strong><p>Kategoriler tek sıcak kodlamayla (<code>min_frequency = 20</code>) ayrı sütunlara çevrildiği için sütun sayısı artar. Sayı tüm eğitim kümesine göredir; katlara göre biraz değişebilir.</p></section></div>
    <div class="two">${yon(0, 'tint', 'Ecenur · L1', o.l1, `L1 cezalı lojistik regresyonun katsayıları sıfır olmayan sütunlar tutuldu (C = ${h(ok(o.l1?.C) ? String(o.l1.C).replace('.', ',') : YOK)}). LR, GaussianNB, Random Forest ve Extra Trees bu kümeyi kullandı.`)}
    ${yon(0, 'mint', 'Ramazan · Karşılıklı bilgi (MI)', o.mi, `Hedefle karşılıklı bilgisi en yüksek ${num(o.mi?.k)} sütun tutuldu. Karar Ağacı, k-NN ve AdaBoost bu kümeyi kullandı; HistGradientBoosting tüm sütunlarla kaldı.`)}</div>
    <section class="panel stack"><h2>Seçilen sütunların girdilere dağılımı</h2>${satir ? `<div class="scroll"><table class="tbl"><tr><th>Girdi</th><th>L1 sütun</th><th>MI sütun</th></tr>${satir}</table></div><small>İki yöntemin ortak seçtiği sütun: ${num(o.ortak_sutun)}. Bu tablo yalnızca hangi girdiden kaç sütun seçildiğini gösterir; bir önem sıralaması değildir.</small>` : na()}</section>
    <section class="panel stack"><h2>Seçim, tüm sütunlarla karşılaştırma</h2><div class="scroll"><table class="tbl"><tr><th>Model</th><th>Üye</th><th>Yöntem</th><th>Tümü (PR-AUC)</th><th>Seçimli (PR-AUC)</th><th>Fark</th><th>Son karar</th></tr>${kars}</table></div><small>Seçim her dış katta yalnızca o katın eğitim bölümüne uyarlandı; doğrulama katı ve test kümesi seçimde kullanılmadı. ${o.ece_tumu_kaynak ? (o.ece_tumu_tam ? 'Ecenur’un “tümü” değerleri ' : '* Ecenur’un “tümü” değerleri üç ondalıklıdır ve ') + `<code>${esc(o.ece_tumu_kaynak)}</code> tablosundan ${o.ece_tumu_tam ? 'okundu' : 'alındı'}.` : ''}</small></section>
    <section class="panel stack"><div class="between"><div><h2>En önemli beş girdi</h2><small>Permütasyon önemi · yalnızca kayıtlı olan modeller</small></div>${ONEMLI.length ? picker('onem', 'Önem modeli', Object.fromEntries(ONEMLI.map(m => [m.id, m.ad])), S.onem) : ''}</div>${onem}<small>${SECILEN && !SECILEN.onem ? `Ekip tercihi ${esc(SECILEN.ad)} için önem değerleri JSON olarak kayıtlı değil, bu yüzden burada gösterilmiyor.` : ''} ${o.onem_kaynak ? 'Kaynak: <code>' + esc(o.onem_kaynak) + '</code>.' : ''}</small></section>`
}

function modellerSayfa() {
  return intro('Modeller', 'Ayrıntılar, karar eşiği ve beş katın değerleri için bir model seçin.') + `<div class="cards">${TUM.map(m => `<button class="panel" data-model="${esc(m.id)}"><div class="between"><div class="iconbox">${icon(MODEL_ICON[m.id] || 'layers')}</div><small>${esc(m.uye)} · ${h(m.id === 'kukla' ? 'Referans' : m.secim || YOK)}</small></div><h3>${esc(m.ad)}${yildiz(m)}</h3><div class="thin"><i style="width:${ok(val(m, 'pr_auc')) ? val(m, 'pr_auc') * 100 : 0}%"></i></div><div class="between"><b>PR-AUC ${fmt(val(m, 'pr_auc'))}</b><small>F1 ${fmt(val(m, 'f1'))}</small></div><small>Karar eşiği ${fmt(m.esik, 4)}</small></button>`).join('')}</div>`
}

function adimMetni(a) {
  const ads = l => (l || []).map(ad).map(esc).join(', ')
  if (a.metric === 'pr_auc' || a.metric === 'f1') return `<b>${METRIK[a.metric]}</b>: lider ${ads(a.leaders)} ${fmt(a.mean, 5)} − SS ${fmt(a.std, 5)} = sınır ${fmt(a.cutoff, 5)} → kalan: ${ads(a.remaining)}`
  if (a.metric === 'simplicity') return `<b>Sadelik</b>: ${Object.entries(a.ranks || {}).map(([k, v]) => `${esc(ad(k))} (${v})`).join(', ')} → kalan: ${ads(a.remaining)}`
  if (a.metric === 'mean_fit_seconds') return `<b>Eğitim süresi (aynı bilgisayar)</b>: ${Object.entries(a.means || {}).map(([k, v]) => `${esc(ad(k))} ${fmt(v, 3)} sn`).join(', ')} → kalan: ${ads(a.remaining)}`
  return esc(a.metric)
}
function karsilastirmaSayfa() {
  const e = D.ekip, dv = e?.dogrulama
  const neden = e ? `<ol class="checks" style="list-style:decimal;padding-left:20px;display:block">${(e.adimlar || []).map(a => `<li style="display:list-item;margin:6px 0">${adimMetni(a)}</li>`).join('')}</ol>
    <p>Kural (protokol §2.3): önce ortalama PR-AUC, sonra seçilen eşiklerde F1. Her adımda liderin ortalamasından onun bir örnek standart sapması çıkarılır; sınırın altında kalanlar elenir. Birden fazla aday kalırsa sadelik sırası (LR &lt; NB &lt; DT &lt; k-NN &lt; RF = ET &lt; AdaBoost &lt; HGB), RF ile ET kalırsa aynı bilgisayardaki eğitim süresi belirler.</p>
    <small>F1 adımı, sadelik sırası ve süre kuralı bazı ÇD sonuçları görüldükten sonra, final testten önce kesinleşti. Bu tercih istatistiksel bir üstünlük göstermez. Bireysel tercihler: ${Object.keys(e.bireysel || {}).length ? Object.entries(e.bireysel).map(([u, v]) => `${esc(u.charAt(0).toUpperCase() + u.slice(1))} → ${esc(ad(v.secilen))}`).join(', ') + '.' : na()}</small>
    <small>Ortak kontrol kodları: ${dv ? (dv.durum === 'tamam' ? '✓ ' : dv.durum === 'hata' ? '✗ ' : '') + esc(dv.mesaj) : na()}</small>` : na('Ekip seçim kaydı yok')
  return intro('Model karşılaştırması', 'Sekiz aday ve ortak kukla model · ayrıntılar için bir satır seçin') +
    `<div class="two"><section class="panel tint" id="liderKart"></section><section class="panel mint"><div class="flex">${icon('check')} Ekip protokolünün tercihi</div><h2>${SECILEN ? `${esc(SECILEN.ad)} · PR-AUC ${fmt(val(SECILEN, 'pr_auc'))}` : na()}</h2><small>Kayıtlı seçimden okunur; ekran filtreleri bu kartı değiştirmez.</small></section></div>` +
    rankPanel(true) + `<section class="panel stack"><h2>Ortalama ± standart sapma</h2><div id="grafik"></div></section><section class="panel stack"><h2>${SECILEN ? esc(SECILEN.ad) + ' neden seçildi?' : 'Ekip seçimi'}</h2>${neden}${link('hata', 'Hataları incele')}</section>`
}

function matris(c, baslik) {
  if (!c || ![c.tn, c.fp, c.fn, c.tp].every(ok)) return na()
  return `<div class="cm" role="table" aria-label="${esc(baslik)}"><div class="h"></div><div class="h">Tahmin: normal</div><div class="h">Tahmin: şüpheli</div><div class="h rh">Gerçek: normal</div><div class="tn"><b>${num(c.tn)}</b>Doğru normal</div><div class="fp"><b>${num(c.fp)}</b>Yanlış alarm</div><div class="h rh">Gerçek: şüpheli</div><div class="fn"><b>${num(c.fn)}</b>Kaçırılan</div><div class="tp"><b>${num(c.tp)}</b>Yakalanan</div></div>`
}
function grupTablosu(rows) {
  return `<div class="scroll"><table class="tbl"><tr><th>Grup</th><th>Satır</th><th>Şüpheli oranı</th><th>PR-AUC</th><th>Duyarlılık</th><th>Kesinlik</th><th>Yanlış alarm</th><th>Kaçırılan</th></tr>${rows.map(([n, g]) => g ? `<tr><td>${n}</td><td>${num(g.satir)}</td><td>${pct(g.pozitif_orani, 2)}</td><td>${fmt(g.pr_auc, 3)}</td><td>${fmt(g.recall, 3)}</td><td>${fmt(g.precision, 3)}</td><td>${num(g.fp)}</td><td>${num(g.fn)}</td></tr>` : `<tr><td>${n}</td><td colspan="7">${na()}</td></tr>`).join('')}</table></div>`
}
function hataSayfa() {
  const m = byId(S.hata)
  const c = m?.hata
  const sec = picker('hataModel', 'Hata analizi modeli', Object.fromEntries(ADAYLAR.map(x => [x.id, x.ad + (x.id === SECILEN_ID ? ' (ekip tercihi)' : '')])), S.hata)
  const maxv = Math.max(1, ...ADAYLAR.map(x => Math.max(x.hata?.fp || 0, x.hata?.fn || 0)))
  const bars = ADAYLAR.map(x => `<div><span>${esc(x.ad)}</span><span class="thin" title="Yanlış alarm"><i style="width:${(x.hata?.fp || 0) / maxv * 100}%;background:var(--amber)"></i></span><b>${num(x.hata?.fp)}</b></div><div><span></span><span class="thin" title="Kaçırılan"><i style="width:${(x.hata?.fn || 0) / maxv * 100}%;background:var(--red)"></i></span><b>${num(x.hata?.fn)}</b></div>`).join('')
  const ts = TEST_OK && m ? T.sonuc[m.id] : null
  const tm = ts ? (() => { const [[tn, fp], [fn, tp]] = ts.matris; return { tn, fp, fn, tp } })() : null
  const testBolum = ts ? `<section class="panel stack"><h2>Final test · ${esc(m.ad)}</h2><small>${num(T.ozet?.satir)} test satırı · eşik ${fmt(ts.esik, 6)} (ÇD’de belirlenen değer)</small><div class="two"><div>${matris(tm, 'Final test karışıklık matrisi')}</div><div class="scroll"><table class="tbl"><tr><th>Test grubu</th>${Object.values(METRIK).map(x => `<th>${x}</th>`).join('')}</tr>${[['Tümü', ts.tum], ['Eğitimde görülmüş', ts.gorulmus], ['Eğitimde görülmemiş', ts.gorulmemis]].map(([n, g]) => `<tr><td>${n}</td>${Object.keys(METRIK).map(k => `<td>${fmt(g?.[k], 3)}</td>`).join('')}</tr>`).join('')}</table></div></div><small>Test dosyasında alt gruplar için yalnızca ölçütler var; alt gruplardaki yanlış alarm ve kaçırılan sayıları kayıtlı değil.</small></section>`
    : `<section class="panel stack"><h2>Final test hataları</h2><p>${T.durum === 'gecersiz' ? 'Test dosyaları kontrollerden geçmediği için test hataları gösterilmiyor.' : 'Final test sonuçları geldiğinde bu modelin test karışıklık matrisi burada, çapraz doğrulamadan ayrı olarak gösterilecek.'}</p>${link('final', 'Final testi durumunu aç')}</section>`
  return intro('Hata analizi', 'Eğitim kümesindeki kat dışı tahminler · 5 katın toplamı, her katta seçilen eşik') +
    `<section class="panel"><div class="between"><div><h2>${m ? esc(m.ad) + yildiz(m) : na()}</h2><small>Çapraz doğrulama · ${num(V.egitim_kayit)} eğitim olayı</small></div>${sec}</div></section>
    <div class="two fade"><section class="panel stack"><h2>Karışıklık matrisi (ÇD)</h2>${matris(c, 'Çapraz doğrulama karışıklık matrisi')}</section>
    <section class="panel stack"><h2>Özet</h2>${item('Yanlış alarm', num(c?.fp))}${item('Kaçırılan şüpheli olay', num(c?.fn))}${item('Yakalanan şüpheli olay', num(c?.tp))}${item('F1 (seçilen eşik)', ms(m?.f1))}${item('Son eşik', fmt(m?.esik, 6))}</section></div>
    <section class="panel stack"><h2>Görülmüş ve görülmemiş girdiler (ÇD)</h2>${m ? grupTablosu([['Eğitimde görülmüş', m.altgrup?.gorulmus], ['Eğitimde görülmemiş', m.altgrup?.gorulmemis]]) : na()}<small>Görülmüş: 12 girdisi eğitim katında aynen bulunan doğrulama satırı.</small></section>
    <section class="panel stack"><h2>Tüm modellerde yanlış alarm ve kaçırılan olay (ÇD)</h2><div class="imp">${bars}</div><div class="legend"><span style="--c:var(--amber)">Yanlış alarm</span><span style="--c:var(--red)">Kaçırılan</span></div></section>` + testBolum
}

const testSirasi = () => ADAYLAR.filter(m => T.sonuc[m.id]).sort((a, b) => T.sonuc[b.id].tum.pr_auc - T.sonuc[a.id].tum.pr_auc)
const tarihT = s => { const m = /^(\d{4})-(\d\d)-(\d\d)[T ](\d\d:\d\d)/.exec(s || ''); return m ? `${m[3]}.${m[2]}.${m[1]} ${m[4]}` : String(s || 'bulundu') }
function finalSayfa() {
  const t = T.durum
  const baslik = t === 'gecerli' ? 'Test sonuçları doğrulandı' : t === 'gecersiz' ? 'Test dosyaları kontrollerden geçmedi' : 'Final testi bekleniyor'
  const dosya = u => { const f = (T.dosyalar || {})[u] || {}; return item(u === 'ecenur' ? 'Ecenur' : 'Ramazan', f.var ? `<code>${esc(f.yol || '')}</code> · ${esc(tarihT(f.tarih))}` : `${na('bekleniyor')} <code>${esc(f.yol || `results/test/${u}.json`)}</code>`) }
  const satirK = (ad, d) => `<li class="${d === true ? 'ok' : d === false ? 'no' : ''}"><i>${d === true ? icon('check', 12) : d === false ? icon('x', 12) : ''}</i>${esc(ad)}</li>`
  const sabit = D.sabit || {}
  const kont = `<ul class="checks">${(T.kontroller || []).length ? T.kontroller.map(k => satirK(k.ad, k.tamam)).join('') :
    [['Ecenur: model kararları sabitlenen hâliyle aynı', sabit.ecenur], ['Ramazan: model kararları sabitlenen hâliyle aynı', sabit.ramazan],
     ['Veri ayrımı ve veri izi'], [`Test satır sayısı (${tamT(V.test_kayit)}) ve alt grup toplamları`], ['Test edilen modeller, ayarlar ve eşikler'],
     ['Ölçütler, karışıklık matrisleri ve ortak kukla model']].map(([x, d]) => satirK(x, d)).join('')}</ul>`
  let sonuc = ''
  if (TEST_OK) {
    const S2 = T.sonuc, liste = testSirasi()
    const tl = k => liste.reduce((b, m) => S2[m.id].tum[k] > (b ? S2[b.id].tum[k] : -1) ? m : b, null)
    const satir = (m, r) => `<tr class="${m.id === SECILEN_ID ? 'sel' : ''} ${m.id === 'kukla' ? 'dummy' : ''}"><td>${adH(m)}${m.id === SECILEN_ID ? ' ★' : ''}</td><td>${esc(m.uye)}</td><td>${fmt(r.esik, 4)}</td>${Object.keys(METRIK).map(k => `<td>${fmt(r.tum[k])}</td>`).join('')}<td>${ok(r.sure) ? sayiT(r.sure, 2) + ' sn' : na()}</td></tr>`
    const sec = SECILEN && S2[SECILEN.id]
    sonuc = `<section class="panel stack"><h2>Final test sonuçları</h2><small>${num(T.ozet.satir)} satır · şüpheli oranı ${pct(T.ozet.pozitif_orani, 2)} · eğitimde görülen ${num(T.ozet.gorulmus_satir)} satır (${pct(T.ozet.gorulmus_orani)}, şüpheli ${pct(T.ozet.gorulmus_pozitif_orani, 2)}) · görülmeyen ${num(T.ozet.gorulmemis_satir)} satır (şüpheli ${pct(T.ozet.gorulmemis_pozitif_orani, 2)})</small><div class="scroll"><table class="tbl"><tr><th>Model</th><th>Üye</th><th>Eşik</th>${Object.values(METRIK).map(x => `<th>${x}</th>`).join('')}<th>Son eğitim</th></tr>${liste.map(m => satir(m, S2[m.id])).join('')}${S2.kukla && KUKLA ? satir(KUKLA, S2.kukla) : ''}</table></div><small>Testte en yüksek PR-AUC: ${tl('pr_auc') ? esc(tl('pr_auc').ad) : na()}. Ortak kukla model bir kez gösterilir. Eğitim süreleri farklı bilgisayarlarda ölçüldüğü için hız karşılaştırması yapılmaz.</small></section>` +
      (sec ? `<div class="two"><section class="panel stack"><h2>${esc(SECILEN.ad)} · ÇD ve test</h2><div class="scroll"><table class="tbl"><tr><th>Ölçüt</th><th>ÇD (ort ± SS)</th><th>Test</th><th>Fark</th></tr>${Object.entries(METRIK).map(([k, n]) => `<tr><td>${n}</td><td>${ms(SECILEN[k])}</td><td>${fmt(sec.tum[k])}</td><td>${ok(val(SECILEN, k)) && ok(sec.tum[k]) ? h((sec.tum[k] - val(SECILEN, k) >= 0 ? '+' : '−') + sayiT(Math.abs(sec.tum[k] - val(SECILEN, k)))) : na()}</td></tr>`).join('')}</table></div><small>Test sonuçlarından sonra hiçbir model, ayar veya eşik değiştirilmez.</small></section><section class="panel stack"><h2>Test karışıklık matrisi</h2>${matris((() => { const [[tn, fp], [fn, tp]] = sec.matris; return { tn, fp, fn, tp } })(), 'Test karışıklık matrisi')}</section></div>` : '')
  }
  return intro('Final testi', `${num(V.test_kayit)} ayrılmış kayıt · ${esc(baslik)}`) +
    `<div class="lower"><section class="panel stack"><div class="iconbox">${icon(t === 'gecerli' ? 'check' : t === 'gecersiz' ? 'alert' : 'lock', 24)}</div><h2>${esc(baslik)}</h2>
    <p>${t === 'gecerli' ? 'İki üyenin test dosyası bulundu ve ekip notebook’undaki <code>test_oku</code> kurallarıyla tutarlı.' : 'Model ayarları ve eşikler sabitlendikten sonra her üye testi kendi notebook’unda bir kez çalıştırır. Test değerleri yalnızca iki dosya da kontrolleri geçince gösterilir; kısmi sonuç gösterilmez.'}</p>
    ${t === 'gecersiz' ? `<div class="banner uyari" role="alert">${icon('alert', 18)}<div><b>Hata:</b> ${esc(T.hata)}<br>Dosyalar olduğu gibi bırakıldı.</div></div>` : ''}
    ${dosya('ecenur')}${dosya('ramazan')}
    <h3 style="margin-top:6px">Doğrulama</h3>${kont}</section>${steps()}</div>` + sonuc +
    `<section class="panel stack"><h2>Bağımsızlık sınırlaması</h2><p>Ecenur’un ön denemesinde farklı bir ayrım kullanıldı. Bugünkü test kümesinin ${num(D.bagimsizlik?.satir)} satırı (${pct(D.bagimsizlik?.oran)}) o denemede eğitim tarafındaydı.</p><small>Kaynak: <code>${esc(D.bagimsizlik?.kaynak || '')}</code></small></section>`
}

const view = { basla, olaylar, dene, sor, genel, veri: veriSayfa, oznitelik: oznitelikSayfa, modeller: modellerSayfa, karsilastirma: karsilastirmaSayfa, hata: hataSayfa, final: finalSayfa }

let ilk = true
function render(animasyon = true) {
  if ($('detail').open) $('detail').close()
  $('page').textContent = pages[S.sayfa][0]
  document.body.classList.toggle('arac', !!ARAC[S.sayfa])
  $('nav').innerHTML = Object.entries(pages).map(([k, [n, i]]) => (k === 'genel' ? '<span class="eyebrow">PROJE SONUÇLARI</span>' : '') + `<a href="#${k}" data-page="${k}" ${k === S.sayfa ? 'aria-current="page"' : ''}>${icon(i, 20)}${n}</a>`).join('')
  $('main').innerHTML = (ARAC[S.sayfa] ? '' : banners()) + view[S.sayfa]()
  if (!ARAC[S.sayfa]) rank()
  if (motion() && animasyon) {
    $('main').animate([{ opacity: .55, transform: 'translateY(4px)' }, { opacity: 1, transform: 'none' }], { duration: 240, easing: 'ease-out' })
    const cards = ilk ? [...document.querySelectorAll('[data-count]')] : []
    if (cards.length) {
      const start = performance.now()
      const say = t => { const v = Math.min(1, Math.max(0, (t - start) / 800)); cards.forEach(c => c.textContent = tamT(Number(c.dataset.count) * (1 - (1 - v) ** 4))); if (v < 1) requestAnimationFrame(say) }
      requestAnimationFrame(say)
    }
  }
  ilk = false
  kaydet()
  $('nav').querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
}
function git(p) {
  if (!pages[p]) return
  S.sayfa = p
  try { history.replaceState(null, '', '#' + p) } catch (e) { }
  render(); window.scrollTo(0, 0)
}
document.addEventListener('click', e => {
  const p = e.target.closest('[data-page]')
  if (p) { e.preventDefault(); git(p.dataset.page); return }
  const m = e.target.closest('[data-model]')
  if (m) { showModel(m.dataset.model); return }
  if (e.target.closest('#back')) { $('detail').close(); if (S.sayfa !== 'karsilastirma') git('karsilastirma'); return }
  if (e.target.closest('#close') || e.target === $('detail')) $('detail').close()
})
document.addEventListener('change', e => {
  const id = e.target.id, v = e.target.value
  if (id === 'metrik' && METRIK[v]) { S.metrik = v; rank() }
  else if (id === 'uye') { S.uye = v; rank() }
  else if (id === 'yon') { S.yon = v; rank() }
  else if (id === 'hataModel' && byId(v)) { S.hata = v; render(false) }
  else if (id === 'onem' && byId(v)) { S.onem = v; render(false) }
  kaydet()
})

const durumMetni = { bekliyor: ['lock', 'Final testi kapalı', 'Model ayarları ve eşikler sabitlendikten sonra iki üye testi kendi notebook’unda bir kez çalıştırır. Bu panel yalnızca sonuçları gösterir; test başlatmaz.'], gecersiz: ['alert', 'Test dosyaları tutarsız', 'Test dosyaları bulundu ama kontrollerden geçmedi. Ayrıntı için Final testi sekmesine bakın.'], gecerli: ['check', 'Final testi tamamlandı', 'İki test dosyası bulundu ve kontrollerden geçti. Sonuçlar Final testi sekmesinde.'] }[T.durum] || ['lock', 'Final testi kapalı', '']
$('status').innerHTML = icon(durumMetni[0], 16) + `<span>${durumMetni[1]}</span>`
$('status').className = T.durum === 'gecerli' ? 'ok' : T.durum === 'gecersiz' ? 'bad' : ''
$('status').setAttribute('aria-label', durumMetni[1] + '. Ayrıntı için tıklayın.')
$('hint').textContent = durumMetni[2]
$('status').onclick = () => git('final')
$('close').innerHTML = icon('close')
$('export').innerHTML = icon('download', 18) + '<span>Taslak raporu indir</span>'
$('export').setAttribute('aria-label', 'Taslak raporu indir')
$('export').title = 'Paneldeki sonuçlarla aynı kaynaktan üretilen HTML taslak'

function rapor() {
  const td = s => `<td>${esc(s)}</td>`
  const satirlar = sirala(ADAYLAR, 'pr_auc', 'azalan').map(m => `<tr>${td(m.ad + (m.id === SECILEN_ID ? ' ★' : ''))}${td(m.uye)}${td(m.secim || '—')}${td(msT(m.pr_auc))}${td(msT(m.f1))}${td(msT(m.recall))}${td(msT(m.precision))}${td(sayiT(m.esik, 4))}</tr>`).join('') +
    (KUKLA ? `<tr><td><i>Kukla model</i></td><td>Ortak</td><td>—</td>${td(msT(KUKLA.pr_auc))}${td(msT(KUKLA.f1))}${td(msT(KUKLA.recall))}${td(msT(KUKLA.precision))}${td(sayiT(KUKLA.esik, 2))}</tr>` : '')
  const adim = (D.ekip?.adimlar || []).map(a => `<li>${adimMetni(a).replace(/<span class="na">([^<]*)<\/span>/g, '$1')}</li>`).join('')
  const test = TEST_OK ? `<h2>Final test</h2><p>${esc(tamT(T.ozet.satir))} satır, şüpheli oranı ${esc(yuzdeT(T.ozet.pozitif_orani, 2))}.</p><table><tr><th>Model</th><th>PR-AUC</th><th>F1</th><th>Duyarlılık</th><th>Kesinlik</th></tr>${[...testSirasi(), ...(KUKLA && T.sonuc.kukla ? [KUKLA] : [])].map(m => `<tr>${td(m.ad)}${Object.keys(METRIK).map(k => td(sayiT(T.sonuc[m.id].tum[k]))).join('')}</tr>`).join('')}</table>` : `<h2>Final test</h2><p>${T.durum === 'gecersiz' ? 'Test dosyaları kontrollerden geçmedi: ' + esc(T.hata) : 'Final test sonuçları henüz eklenmedi.'}</p>`
  return `<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>CyberCloud · Taslak rapor</title><style>body{font:15px/1.6 "Segoe UI",Arial,sans-serif;color:#182940;max-width:1000px;margin:4% auto;padding:16px}table{width:100%;border-collapse:collapse;text-align:left;font-size:14px}td,th{padding:6px;border-bottom:1px solid #dde5ef}th,h3{color:#075af5}small{color:#44566e}</style></head><body>
  <h3>CyberCloud · BETH / FET445 · TASLAK</h3><h1>Şüpheli olay tespiti</h1>
  <p>${esc(tamT(V.ham_kayit))} ham kayıt, ${esc(tamT(V.tekil_kayit))} tekil kayıt. Eğitim kümesinde ${esc(tamT(V.egitim_kayit))} kaydın ${esc(tamT(V.egitim_supheli))} tanesi şüpheli. ${esc(tamT(V.test_kayit))} kayıt final testi için ayrıldı.</p>
  <h2>5 katlı çapraz doğrulama (ortalama ± örnek SS)</h2><table><tr><th>Model</th><th>Üye</th><th>Seçim</th><th>PR-AUC</th><th>F1</th><th>Duyarlılık</th><th>Kesinlik</th><th>Eşik</th></tr>${satirlar}</table>
  <p><small>PR-AUC için Average Precision kullanıldı. F1, duyarlılık ve kesinlik her dış katta iç doğrulamayla seçilen eşikte hesaplandı. ★ ekip tercihi.</small></p>
  <h2>Model seçimi</h2><p>Ekip tercihi: <b>${esc(SECILEN ? SECILEN.ad : YOK)}</b> (protokol §2.3).</p><ol>${adim}</ol><p><small>F1 adımı, sadelik sırası ve süre kuralı bazı ÇD sonuçları görüldükten sonra, final testten önce kesinleşti.</small></p>
  ${test}
  <h2>Sınırlılıklar</h2><p>Çapraz doğrulamada doğrulama satırlarının ${esc(D.gorulme ? yuzdeT(D.gorulme.gorulmus / D.gorulme.toplam) : YOK)} kadarının 12 girdisi eğitimde de vardı; yeni sunuculara genelleme belirsiz. Ön denemenin eğitim bölümü bugünkü test kümesiyle ${esc(tamT(D.bagimsizlik?.satir))} satırda örtüşüyor.</p>
  <p><small>Oluşturma: ${esc(D.olusturma || '')} · Kaynak: results/ altındaki JSON kayıtları · BETH Dataset, Highnam vd. (2021).</small></p></body></html>`
}
$('export').onclick = () => {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([rapor()], { type: 'text/html;charset=utf-8' }))
  a.download = 'CyberCloud_Taslak_Rapor.html'
  document.body.append(a); a.click(); a.remove()
  setTimeout(() => URL.revokeObjectURL(a.href), 9000)
}

render()
