'use strict'
const gonder = (type, ek = {}) => window.parent.postMessage({ isStreamlitMessage: true, type, ...ek }, '*')
const oturum = Date.now().toString(36)
let istekNo = 0, bekleyen = null
const sira = []
function iste(istek, anahtar) {
  return new Promise(cevap => {
    const eski = anahtar ? sira.findIndex(x => x.anahtar === anahtar) : -1
    if (eski >= 0) sira.splice(eski, 1)[0].cevap(null)
    sira.push({ istek, anahtar, cevap }); ilerle()
  })
}
function ilerle() {
  if (bekleyen || !sira.length) return
  bekleyen = sira.shift(); bekleyen.no = `${oturum}-${++istekNo}`
  gonder('streamlit:setComponentValue', { value: { no: bekleyen.no, ...bekleyen.istek }, dataType: 'json' })
}
function yanitGeldi(y) {
  if (!bekleyen || !y || y.no !== bekleyen.no) return
  const b = bekleyen; bekleyen = null; b.cevap(y); ilerle()
}

let H = { hazir: false }, B = null
const A = { tarama: null, yukleniyor: '', hata: '', secili: null, detay: null, tur: 'hepsi', surec: '', hesap: '', ara: '', adet: 12, isaret: new Set(), sade: true, dene: null, deneSonuc: null, fazla: false }
try { A.sade = localStorage.getItem('cybercloud-gorunum') !== 'teknik' } catch (e) { }

const SUREC = { ps: 'Çalışan programları listeler', sshd: 'Uzaktan bağlantı (SSH) servisi', bash: 'Komut satırı', sh: 'Komut satırı', systemd: 'Sistemi başlatan ana servis', systemctl: 'Servisleri yönetir', 'systemd-udevd': 'Donanım olaylarını yönetir', 'systemd-logind': 'Oturumları yönetir', 'systemd-tmpfile': 'Geçici dosyaları düzenler', 'systemd-user-ru': 'Kullanıcı oturum klasörünü hazırlar', 'systemd-journal': 'Sistem günlüğünü tutar', 'systemd-network': 'Ağ ayarlarını yönetir', 'systemd-resolve': 'Alan adlarını çözer', cron: 'Zamanlanmış görev servisi', 'run-parts': 'Bir klasördeki betikleri sırayla çalıştırır', 'amazon-ssm-agen': 'Amazon sunucu yönetim aracı', 'ssm-agent-worke': 'Amazon sunucu yönetim aracı', 'landscape-sysin': 'Sistem bilgisini özetler', cat: 'Dosya içeriğini gösterir', grep: 'Metin arar', cut: 'Metin parçası keser', awk: 'Metin işler', sed: 'Metin düzenler', date: 'Tarihi gösterir', uname: 'Sistem bilgisini gösterir', rm: 'Dosya siler', mv: 'Dosya taşır', cp: 'Dosya kopyalar', ls: 'Klasör içeriğini listeler', tar: 'Dosya arşivler', passwd: 'Parola değiştirir', sudo: 'Komutu yönetici yetkisiyle çalıştırır', curl: 'İnternetten veri alır', wget: 'İnternetten dosya indirir', sleep: 'Bir süre bekler', snapd: 'Uygulama paketlerini yönetir', 'dbus-daemon': 'Programlar arası mesajlaşma servisi', rsyslogd: 'Sistem günlüğünü tutar', whoami: 'Kullanıcı adını gösterir', id: 'Kullanıcı bilgisini gösterir', find: 'Dosya arar', mkdir: 'Klasör oluşturur', chmod: 'Dosya izinlerini değiştirir', python3: 'Python programı', scp: 'Uzaktan dosya kopyalar' }
const OLAY = { open: 'Dosya açıldı', openat: 'Dosya açıldı', security_file_open: 'Dosya açma isteği', close: 'Dosya kapatıldı', stat: 'Dosya bilgisi okundu', lstat: 'Dosya bilgisi okundu', fstat: 'Dosya bilgisi okundu', access: 'Dosya izni kontrol edildi', getdents64: 'Klasör içeriği listelendi', unlink: 'Dosya silindi', unlinkat: 'Dosya silindi', security_inode_unlink: 'Dosya silme isteği', symlink: 'Kısayol oluşturuldu', connect: 'Ağ bağlantısı denendi', socket: 'Ağ bağlantı noktası açıldı', bind: 'Ağ adresi ayarlandı', listen: 'Bağlantı beklemeye başlandı', accept: 'Gelen bağlantı kabul edildi', accept4: 'Gelen bağlantı kabul edildi', getsockname: 'Ağ adresi okundu', clone: 'Yeni süreç oluşturuldu', execve: 'Program çalıştırıldı', security_bprm_check: 'Program çalıştırma isteği', kill: 'Bir sürece sinyal gönderildi', prctl: 'Süreç ayarı değiştirildi', sched_process_exit: 'Süreç sona erdi', cap_capable: 'Yetki kontrol edildi', setuid: 'Kullanıcı kimliği değiştirildi', setgid: 'Grup kimliği değiştirildi', setreuid: 'Kullanıcı kimliği değiştirildi', setregid: 'Grup kimliği değiştirildi', dup: 'Dosya bağlantısı kopyalandı', dup2: 'Dosya bağlantısı kopyalandı', dup3: 'Dosya bağlantısı kopyalandı', mount: 'Disk bağlandı', umount: 'Disk ayrıldı', mknod: 'Özel dosya oluşturuldu', chmod: 'Dosya izni değiştirildi', fchmod: 'Dosya izni değiştirildi', chown: 'Dosya sahibi değiştirildi', fchown: 'Dosya sahibi değiştirildi' }
const surecT = s => Object.hasOwn(SUREC, s) ? SUREC[s] : ''
const olayT = s => Object.hasOwn(OLAY, s) ? OLAY[s] : s
const hesapTur = u => u === 0 ? 'Yönetici (root)' : u < 1000 ? 'Sistem hesabı' : 'Normal kullanıcı'
const olayAdi = id => B?.olaylar.find(o => o[0] === id)?.[1] || `olay ${id}`
const esikEt = () => B.esikler[B.secilen]
const supheliMi = o => o.p >= esikEt()
const puanT = p => A.sade ? String(Math.floor(p * 100)) : sayiT(p, 4)
const rozet = s => `<span class="rz ${s ? 'y' : 'n'}">${s ? 'Şüpheli' : 'Normal'}</span>`
const secenek = (v, t, c) => `<option value="${esc(v)}" ${String(v) === String(c) ? 'selected' : ''}>${esc(t)}</option>`
const acilir = (id, ad, ic) => `<div class="picker"><select id="${id}" aria-label="${esc(ad)}">${ic}</select>${icon('down', 16)}</div>`
const bekle = t => `<section class="panel bekle" role="status"><i class="cark"></i><span>${esc(t)}</span></section>`
const aracYenile = () => { if (['basla', 'olaylar', 'dene', 'sor'].includes(S.sayfa)) render(false) }

function hazirDegil() {
  if (H.hata) return `<div class="banner uyari" role="alert">${icon('alert', 18)}<div><b>${esc(H.hata)}</b></div></div>`
  if (A.yukleniyor === 'hazirla') return bekle('Sekiz model eğitim verisiyle hazırlanıyor. Bir dakikayı bulabilir, sayfayı kapatma.')
  return `<section class="panel stack"><h2>Modeller bu bilgisayarda henüz hazır değil</h2>${H.veri_var
    ? `<p>Eğitim verisi bulundu. Bir kez hazırlayınca dosyaya kaydedilir, tekrar gerekmez.</p>${A.hata ? `<div class="banner uyari" role="alert">${icon('alert', 18)}<div>${esc(A.hata)}</div></div>` : ''}<div><button class="primary" id="hazirla">Modelleri hazırla</button></div>`
    : `<p>Model dosyası (<code>dashboard/model/cybercloud.joblib</code>) ya da eğitim verisi (<code>data/processed/main.parquet</code>) bulunamadı. Proje sonuçları sayfaları yine de çalışır.</p>`}</section>`
}

function basla() {
  const kart = (p, c, i, b, s) => `<button class="kap" data-page="${p}"><div class="iconbox ${c}">${icon(i, 26)}</div><div><b>${b}</b><small>${s}</small></div>${icon('next', 20)}</button>`
  return $('hero').innerHTML + `<h2 class="soru">Nereden başlamak istersin?</h2><div class="dort">
    ${kart('olaylar', '', 'search', 'Olaylara göz at', 'Örnek kaydı ya da kendi dosyanı aç, istediğin olaya bak')}
    ${kart('dene', 'c1', 'edit', 'Bir olay dene', 'Bilgileri değiştir, sonucun nasıl değiştiğini gör')}
    ${kart('sor', 'c3', 'compare', 'Modellere sor', 'Aynı olay için sekiz model ne diyor?')}
    ${kart('genel', 'c2', 'data', 'Proje sonuçları', 'Veri, modeller, hatalar ve final testi')}</div>` + (H.hazir ? '' : hazirDegil())
}

async function taramaIste(istek, tur) {
  Object.assign(A, { yukleniyor: tur, hata: '' }); aracYenile()
  const y = await iste(istek, 'tara'); if (!y) return
  A.yukleniyor = ''
  if (y.hata) A.hata = y.hata
  else {
    y.tarama.olaylar.forEach((o, i) => o.i = i)
    Object.assign(A, { tarama: y.tarama, secili: null, detay: null, tur: 'hepsi', surec: '', hesap: '', ara: '', adet: 12, isaret: new Set() })
  }
  aracYenile()
}
const ornekAc = () => taramaIste({ tur: 'ornek' }, 'ornek')
async function dosyaAc(f) {
  if (!f) return
  if (f.size > 150e6) { A.hata = 'Dosya çok büyük. En fazla 150 MB yükleyebilirsin.'; aracYenile(); return }
  Object.assign(A, { yukleniyor: 'dosya', hata: '' }); aracYenile()
  try {
    const buf = new Uint8Array(await new Response(f.stream().pipeThrough(new CompressionStream('gzip'))).arrayBuffer())
    let s = ''; for (let i = 0; i < buf.length; i += 32768) s += String.fromCharCode.apply(null, buf.subarray(i, i + 32768))
    await taramaIste({ tur: 'dosya', ad: f.name, icerik: btoa(s) }, 'dosya')
  } catch (e) { Object.assign(A, { yukleniyor: '', hata: 'Dosya okunamadı.' }); aracYenile() }
}
function suzulen() {
  const q = A.ara.trim().toLocaleLowerCase('tr')
  return A.tarama.olaylar.filter(o => (A.tur === 'hepsi' || (A.tur === 'isaret' ? A.isaret.has(o.i) : supheliMi(o) === (A.tur === 'supheli'))) &&
    (!A.surec || o.processName === A.surec) && (!A.hesap || hesapTur(o.userId) === A.hesap) &&
    (!q || `${o.processName} ${o.eventName} ${surecT(o.processName)} ${olayT(o.eventName)} ${o.userId}`.toLocaleLowerCase('tr').includes(q)))
}
function harita(list) {
  const W = 780, Y = 270, ust = 16, alt = 34, e = esikEt()
  const turler = ['Yönetici (root)', 'Sistem hesabı', 'Normal kullanıcı'].filter(t => A.tarama.olaylar.some(o => hesapTur(o.userId) === t))
  const g = W / turler.length, y = p => ust + (1 - p) * (Y - ust - alt), kar = i => { const v = Math.sin((i + 1) * 12.9898) * 43758.5453; return v - Math.floor(v) }
  const nokta = o => { const s = supheliMi(o), x = turler.indexOf(hesapTur(o.userId)) * g + 16 + kar(o.i) * (g - 32); return `<circle data-olay="${o.i}" cx="${x.toFixed(1)}" cy="${y(o.p).toFixed(1)}" r="${(3.4 + Math.min(4, Math.log10(o.n) * 1.6) + (o.i === A.secili ? 2.5 : 0)).toFixed(1)}" class="${s ? 'sp' : 'nr'}${o.i === A.secili ? ' secili' : ''}"><title>${esc(o.processName)} · ${esc(o.eventName)} · ${puanT(o.p)}</title></circle>` }
  const s = list.filter(o => o.i !== A.secili), son = list.find(o => o.i === A.secili)
  return `<svg class="harita" viewBox="0 0 ${W} ${Y}" role="img" aria-label="Olay haritası: ${list.length} farklı olay, ${list.filter(supheliMi).length} tanesi eşiğin üstünde">${turler.map((t, i) => `${i ? `<line x1="${i * g}" x2="${i * g}" y1="6" y2="${Y - alt + 8}" class="ayir"/>` : ''}<text x="${i * g + g / 2}" y="${Y - 8}" text-anchor="middle">${t}</text>`).join('')}<line x1="0" x2="${W}" y1="${y(e)}" y2="${y(e)}" class="esik"/><text x="4" y="${y(e) + (innerWidth <= 760 ? 26 : 15)}">${A.sade ? 'Üstü şüpheli' : 'eşik ' + sayiT(e, 4)}</text>${[...s].reverse().map(nokta).join('')}${son ? nokta(son) : ''}</svg>`
}
function olayTablo(list) {
  if (!list.length) return `<p class="bos">Bu seçime uyan olay yok.</p>`
  const T1 = A.sade, satir = o => `<tr data-olay="${o.i}" tabindex="0" class="${o.i === A.secili ? 'sel' : ''}"><td><b>${esc(o.processName)}</b>${T1 && surecT(o.processName) ? `<small>${surecT(o.processName)}</small>` : ''}</td><td>${esc(T1 ? olayT(o.eventName) : o.eventName)}</td>${T1 ? `<td class="gizle">${hesapTur(o.userId)}</td>` : `<td>${o.userId}</td><td class="gizle">${o.returnValue}</td>`}<td class="gizle">${tamT(o.n)}</td><td>${T1 ? rozet(supheliMi(o)) : `<span class="${supheliMi(o) ? 'kirmizi' : ''}">${puanT(o.p)}</span>`}</td></tr>`
  return `<div class="scroll"><table class="tbl olaytbl"><tr><th>Süreç</th><th>${T1 ? 'Ne oldu?' : 'eventName'}</th>${T1 ? '<th class="gizle">Hesap</th>' : '<th>userId</th><th class="gizle">returnValue</th>'}<th class="gizle">Kaç kez</th><th>${T1 ? 'Sonuç' : 'Puan'}</th></tr>${list.slice(0, A.adet).map(satir).join('')}</table></div>${list.length > A.adet ? `<button id="dahaFazla">Daha fazla göster (${tamT(list.length - A.adet)})</button>` : ''}`
}
function etkiler(d) {
  const enb = Math.max(...d.etkiler.map(e => Math.abs(e[1]))), ilk = d.etkiler.filter(e => Math.abs(e[1]) >= Math.max(.005, A.sade ? enb * .04 : 0)).slice(0, A.sade ? 3 : 6), mx = Math.max(.05, enb)
  if (!ilk.length) return '<small>Bu sonuçta tek başına öne çıkan bir bilgi yok.</small>'
  return `<div class="etki">${ilk.map(([a, v]) => `<div><span>${esc(a)}</span><span class="thin"><i style="width:${Math.abs(v) / mx * 100}%;background:var(--${v > 0 ? 'red' : 'mint'})"></i></span><small>${A.sade ? (v > 0 ? 'şüpheyi artırıyor' : 'şüpheyi azaltıyor') : (v > 0 ? '+' : '') + sayiT(v, 3)}</small></div>`).join('')}</div>`
}
const uyarilar = d => d.yeni_surec ? `<div class="notes">Model bu süreci hiç görmedi, sonuç belirsiz olabilir.</div>` : d.yeni_birlesim ? `<div class="notes">Model bu birleşimi hiç görmedi, sonuç belirsiz olabilir.</div>` : ''
const puanKutu = (p, s) => `<div class="puan"><b class="${s ? 'kirmizi' : ''}">${puanT(p)}</b><div>${rozet(s)}<small>${A.sade ? 'Modelin tahmini, 100 üzerinden' : `Extra Trees puanı, eşik ${sayiT(esikEt(), 4)}`}</small></div></div>`
const teknikSatir = o => A.sade ? '' : `<div class="alanlar">${[['userId', o.userId], ['eventId', o.eventId], ['argsNum', o.argsNum], ['returnValue', o.returnValue], ['stackDepth', o.stackDepth], ['mountNamespace', o.mountNamespace]].map(([a, v]) => `<span>${a} <b>${v}</b></span>`).join('')}</div>`
const olayBaslik = o => `<div><h2>${esc(o.processName)}</h2><small>${esc(A.sade ? olayT(o.eventName) : o.eventName)} · ${hesapTur(o.userId)}</small></div>`
function ayrintiPanel() {
  const o = A.tarama.olaylar[A.secili]
  if (!o) return `<section class="panel ayrinti bosluk"><div class="iconbox">${icon('search', 22)}</div><p>Haritadan ya da listeden bir olay seç, ayrıntısı burada açılsın.</p></section>`
  const d = A.detay
  return `<section class="panel stack ayrinti">${olayBaslik(o)}${puanKutu(o.p, supheliMi(o))}${teknikSatir(o)}
    ${d ? (d.hata ? `<small>${esc(d.hata)}</small>` : `<div class="stack"><h3>Sonucu etkileyenler</h3>${etkiler(d)}</div>${uyarilar(d)}`) : '<small>Hesaplanıyor…</small>'}
    <small>${o.oy} / 8 model şüpheli buldu</small>
    <div class="ist"><button id="degistir">${icon('edit', 16)}Değiştirip dene</button><button id="modellere">${icon('compare', 16)}Modellere sor</button><button id="benzer">${icon('copy', 16)}Aynı süreci göster</button><button id="isaretle" aria-pressed="${A.isaret.has(o.i)}">${icon('flag', 16)}${A.isaret.has(o.i) ? 'İşareti kaldır' : 'İşaretle'}</button></div></section>`
}
function olaylar() {
  const ust = intro('Olaylar', A.tarama ? `${esc(A.tarama.ad)} · ${tamT(A.tarama.toplam)} olay${A.tarama.ad === 'Örnek kayıt' ? ' · eğitim verisinden' : ''}` : '')
  if (!H.hazir) return ust + hazirDegil()
  const kaynak = `<div class="kaynak"><button id="ornekAc">${icon('file', 17)}Örnek kayıt</button><button id="dosyaSec">${icon('up', 17)}Kendi dosyam</button><input type="file" id="dosya" accept=".csv,text/csv" hidden><button id="sablon" class="yazi">Dosya biçimi örneğini indir</button></div>`
  const hata = A.hata ? `<div class="banner uyari" role="alert">${icon('alert', 18)}<div>${esc(A.hata)}</div></div>` : ''
  if (A.yukleniyor) return ust + kaynak + bekle(A.yukleniyor === 'dosya' ? 'Dosyan okunuyor ve olaylar puanlanıyor…' : 'Örnek kayıt açılıyor…')
  if (!A.tarama) { if (!A.hata) setTimeout(ornekAc); return ust + kaynak + (hata || bekle('Örnek kayıt açılıyor…')) }
  const R = A.tarama, L = suzulen(), sr = {}
  R.olaylar.forEach(o => sr[o.processName] = (sr[o.processName] || 0) + 1)
  const cip = (k, t) => `<button class="cip" data-tur="${k}" aria-pressed="${A.tur === k}">${t}</button>`
  const notlar = [R.kesildi && 'Dosya çok uzun, ilk 300.000 satır okundu.', R.atlanan && `${tamT(R.atlanan)} satır okunamadığı için atlandı.`, R.farkli > R.olaylar.length && `${tamT(R.farkli)} farklı olaydan ${tamT(R.olaylar.length)} tanesi listeleniyor. Sayılar dosyanın tamamına ait.`, R.yeni_surec.length && `Modelin hiç görmediği süreçler: ${R.yeni_surec.join(', ')}. Sonuçları belirsiz olabilir.`].filter(Boolean)
  return ust + kaynak + hata + `<div class="suz">${cip('hepsi', `Tümü ${tamT(R.toplam)}`)}${cip('supheli', `Şüpheli ${tamT(R.supheli)}`)}${cip('normal', `Normal ${tamT(R.toplam - R.supheli)}`)}${A.isaret.size || A.tur === 'isaret' ? cip('isaret', `İşaretli ${A.isaret.size}`) : ''}
    ${acilir('fSurec', 'Süreç', secenek('', 'Tüm süreçler', A.surec) + Object.entries(sr).sort((a, b) => b[1] - a[1]).map(([k]) => secenek(k, k, A.surec)).join(''))}
    ${acilir('fHesap', 'Hesap', ['', 'Yönetici (root)', 'Sistem hesabı', 'Normal kullanıcı'].map(k => secenek(k, k || 'Tüm hesaplar', A.hesap)).join(''))}
    <label class="ara">${icon('search', 16)}<input id="ara" type="search" placeholder="Ara" aria-label="Süreç veya olay ara" value="${esc(A.ara)}"></label></div>
    <div class="iki"><section class="panel stack"><div class="between cardhead"><div><h2>Olay haritası</h2><small>Yukarı çıktıkça şüphe artar</small></div><button id="listeIndir">${icon('download', 16)}Listeyi indir</button></div><div id="hrt">${harita(L)}</div><div id="tablo">${olayTablo(L)}</div></section><div id="ayr">${ayrintiPanel()}</div></div>
    ${notlar.length ? `<div class="notes">${notlar.map(esc).join('<br>')}</div>` : ''}`
}
function olaylarParca() { if (!$('hrt')) return; const L = suzulen(); $('hrt').innerHTML = harita(L); $('tablo').innerHTML = olayTablo(L); $('ayr').innerHTML = ayrintiPanel() }
async function olaySec(i) {
  Object.assign(A, { secili: i, detay: null }); if (S.sayfa === 'olaylar') olaylarParca(); else aracYenile()
  const y = await iste({ tur: 'olay', olay: A.tarama.olaylar[i] }, 'olay'); if (!y || A.secili !== i) return
  A.detay = y.olay || { hata: y.hata }; if (S.sayfa !== 'olaylar') aracYenile(); else if ($('ayr')) $('ayr').innerHTML = ayrintiPanel()
}

const ILK = { userId: 0, mountNamespace: 4026531840, processName: 'sshd', eventId: 257, argsNum: 4, returnValue: 0, stackDepth: 0, isOSProcess: 0, isOSParent: 1 }
async function deneHesapla() {
  A.deneBekle = true; $('deneSonuc')?.classList.add('soluk')
  const y = await iste({ tur: 'olay', olay: { ...A.dene } }, 'dene'); if (!y) return
  A.deneBekle = false; A.deneOnceki = A.deneSonuc?.puanlar?.[B.secilen] ?? null
  A.deneSonuc = y.olay || { hata: y.hata }; if (S.sayfa === 'dene' && $('deneSonuc')) { $('deneSonuc').innerHTML = deneSonuc(); $('deneSonuc').classList.remove('soluk') }
}
function deneSonuc() {
  const d = A.deneSonuc
  if (!d) return '<small>Hesaplanıyor…</small>'
  if (d.hata) return `<div class="banner uyari" role="alert">${icon('alert', 18)}<div>${esc(d.hata)}</div></div>`
  const p = d.puanlar[B.secilen], f = A.deneOnceki == null ? 0 : p - A.deneOnceki, oy = Object.entries(d.puanlar).filter(([k, v]) => v >= B.esikler[k]).length
  return `${puanKutu(p, p >= esikEt())}<div class="cubuk"><i style="width:${p * 100}%;background:var(--${p >= esikEt() ? 'red' : 'mint'})"></i><b style="left:${esikEt() * 100}%"></b></div>
    <small>${Math.abs(f) < .005 ? 'Koyu çizgi: şüpheli sınırı' : `Son değişiklikle puan ${f > 0 ? 'yükseldi' : 'düştü'} (${f > 0 ? '+' : '−'}${A.sade ? Math.max(1, Math.round(Math.abs(f) * 100)) : sayiT(Math.abs(f), 3)}).`}</small>
    <h3>Sonucu etkileyenler</h3>${etkiler(d)}${uyarilar(d)}<div class="ist"><button id="deneModeller">${icon('compare', 16)}Modellere sor (${oy} / 8 şüpheli)</button></div>`
}
function dene() {
  const ust = intro('Bir olay dene', 'Bilgileri değiştir, sonuç kendiliğinden güncellensin')
  if (!H.hazir) return ust + hazirDegil()
  if (!A.dene) A.dene = { ...ILK }
  if (!A.deneSonuc && !A.deneBekle) setTimeout(deneHesapla)
  const D1 = A.dene, alan = (t, ic, y = '') => `<label class="alan"><span>${t}</span>${ic}${y ? `<small>${y}</small>` : ''}</label>`
  const say = (k, min) => `<input type="number" step="1" ${min != null ? `min="${min}"` : ''} data-alan="${k}" value="${D1[k]}">`
  const users = B.kullanicilar.map(k => k[0]).sort((a, b) => a - b); if (!users.includes(D1.userId)) users.push(D1.userId)
  const evs = B.olaylar.map(e => [e[0], e[1]]); if (!evs.some(e => e[0] === D1.eventId)) evs.push([D1.eventId, `olay ${D1.eventId}`])
  const mn = B.alanlar.map(a => a[0]); if (!mn.includes(D1.mountNamespace)) mn.push(D1.mountNamespace)
  const adi = ([id, a]) => A.sade && olayT(a) !== a ? `${olayT(a)} (${a})` : a
  const evet = (k, t) => alan(t, acilirAlan(k, [[0, 'Hayır'], [1, 'Evet']], D1[k]))
  const fazla = `${alan('Argüman sayısı', say('argsNum', 0))}${alan('Dönüş değeri', say('returnValue'), 'Eksi değer genelde hata demek')}${alan('Çağrı derinliği', say('stackDepth', 0))}${alan('Çalışma alanı', acilirAlan('mountNamespace', mn.map(m => [m, m === 4026531840 ? 'Varsayılan' : String(m)]), D1.mountNamespace))}${evet('isOSParent', 'İşletim sistemi süreci mi başlatmış?')}${evet('isOSProcess', 'Kendisi işletim sistemi süreci mi?')}`
  return ust + `<div class="iki dene"><section class="panel stack"><div class="between cardhead"><h2>Olay</h2><div class="seg"><button data-hazir="supheli">Şüpheli örnek</button><button data-hazir="normal">Normal örnek</button></div></div>
    <div class="alanlar2">${alan('Kullanıcı hesabı', acilirAlan('userId', users.map(u => [u, `${hesapTur(u)} · ${u}`]), D1.userId))}${alan('Süreç adı', `<input type="text" maxlength="64" data-alan="processName" list="surecler" value="${esc(D1.processName)}" autocomplete="off" spellcheck="false">`, surecT(D1.processName))}${alan('Ne oldu?', acilirAlan('eventId', evs.sort((a, b) => adi(a).localeCompare(adi(b), 'tr')).map(e => [e[0], adi(e)]), D1.eventId))}</div>
    <datalist id="surecler">${B.surecler.map(s => `<option value="${esc(s[0])}">`).join('')}</datalist>
    <details id="fazla" ${A.fazla || !A.sade ? 'open' : ''}><summary>Diğer bilgiler</summary><div class="alanlar2">${fazla}</div></details></section>
    <section class="panel stack ayrinti" id="deneSonuc" aria-live="polite">${deneSonuc()}</section></div>`
}
const acilirAlan = (k, l, c) => `<div class="picker"><select data-alan="${k}">${l.map(([v, t]) => secenek(v, t, c)).join('')}</select>${icon('down', 16)}</div>`
function alanDegisti(el) {
  const k = el.dataset.alan, v = el.value.trim()
  if (k === 'processName') { if (!v || v === A.dene[k]) return; A.dene[k] = v; const s = el.parentElement.querySelector('small'); if (s) s.textContent = surecT(v) }
  else { const n = Number(v); if (v === '' || !Number.isSafeInteger(n) || (el.min !== '' && el.min != null && n < Number(el.min))) { el.setAttribute('aria-invalid', 'true'); return } el.removeAttribute('aria-invalid'); if (n === A.dene[k]) return; A.dene[k] = n }
  deneHesapla()
}
const kopya = o => Object.fromEntries(Object.keys(ILK).map(k => [k, o[k]]))
async function hazirOrnek(tur) {
  if (!A.tarama) await taramaIste({ tur: 'ornek' }, 'ornek')
  const l = (A.tarama?.olaylar || []).filter(o => supheliMi(o) === (tur === 'supheli')); if (!l.length) return
  Object.assign(A, { dene: kopya(l[Math.floor(Math.random() * l.length)]), deneSonuc: null, deneBekle: false }); aracYenile()
}

function sor() {
  const ust = intro('Modellere sor', 'Aynı olay için sekiz model ne diyor?')
  if (!H.hazir) return ust + hazirDegil()
  if (!A.tarama) { if (!A.hata && !A.yukleniyor) setTimeout(ornekAc); return ust + (A.hata ? `<div class="banner uyari" role="alert">${icon('alert', 18)}<div>${esc(A.hata)}</div></div>` : bekle('Olaylar açılıyor…')) }
  const ayri = A.tarama.olaylar.filter(o => o.oy > 0 && o.oy < 8).sort((a, b) => Math.abs(a.oy - 4) - Math.abs(b.oy - 4) || b.p - a.p)
  if (A.secili == null && !A.sorDene) { const i = (ayri[0] || A.tarama.olaylar[0]).i; setTimeout(() => { if (A.secili == null) olaySec(i) }); return ust + bekle('Modeller puanlıyor…') }
  const o = A.sorDene ? { ...A.dene, eventName: olayAdi(A.dene.eventId) } : A.tarama.olaylar[A.secili], d = A.sorDene ? A.deneSonuc : A.detay
  let sag = '<small>Hesaplanıyor…</small>'
  if (d?.hata) sag = `<small>${esc(d.hata)}</small>`
  else if (d) {
    const l = Object.entries(d.puanlar).map(([k, p]) => ({ k, p, e: B.esikler[k], s: p >= B.esikler[k] })), n = l.filter(x => x.s).length
    sag = `<p class="oyozet"><b>${n === 8 ? 'Sekiz model de şüpheli' : n === 0 ? 'Sekiz model de normal' : `${n} model şüpheli, ${8 - n} model normal`}</b> buldu.</p><div class="oylar">${l.sort((a, b) => b.s - a.s || (a.k === B.secilen ? -1 : b.k === B.secilen ? 1 : 0)).map(x => `<div class="oy"><span>${esc(ad(x.k))}${x.k === B.secilen ? ' <em class="star">Ekip tercihi</em>' : ''}</span><div class="cubuk"><i style="width:${x.p * 100}%;background:var(--${x.s ? 'red' : 'mint'})"></i><b style="left:${x.e * 100}%"></b></div>${A.sade ? '' : `<small>${sayiT(x.p, 4)} / ${sayiT(x.e, 4)}</small>`}${rozet(x.s)}</div>`).join('')}</div>
      <small>Koyu çizgi: modelin kendi eşiği</small>`
  }
  return ust + `<div class="iki sor"><section class="panel stack"><div class="between cardhead">${olayBaslik(o)}<div class="seg"><button id="rastgele">Rastgele olay</button><button id="sorDegistir">${icon('edit', 15)}Değiştirip dene</button></div></div>${teknikSatir(o)}${sag}</section>
    <section class="panel stack"><div><h2>Modellerin ayrıştığı olaylar</h2><small>${ayri.length ? `${esc(A.tarama.ad)}: ${tamT(ayri.length)} olayda farklı karar verdiler` : 'Bu kayıtta sekiz model de aynı kararları verdi'}</small></div><div class="ayrilan">${ayri.filter((x, i) => ayri.findIndex(y => y.processName === x.processName && y.eventName === x.eventName) === i).slice(0, 9).map(x => `<button data-olay="${x.i}" class="${!A.sorDene && x.i === A.secili ? 'sec' : ''}"><span><b>${esc(x.processName)}</b><small>${esc(A.sade ? olayT(x.eventName) : x.eventName)}</small></span><span class="pil">${x.oy} / 8</span></button>`).join('')}</div></section></div>`
}

function csvIndir(ad, satirlar) {
  const h = v => { let s = String(v ?? ''); if (/^[=+@\t\r]/.test(s)) s = "'" + s; return /[",\n;]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s }
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(['\ufeff' + satirlar.map(r => r.map(h).join(',')).join('\r\n')], { type: 'text/csv;charset=utf-8' }))
  a.download = ad; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 9000)
}
function sablonIndir() {
  csvIndir('CyberCloud_ornek_dosya.csv', [['processId', 'parentProcessId', 'userId', 'mountNamespace', 'processName', 'eventId', 'eventName', 'argsNum', 'returnValue', 'stackDepth'],
    [381, 1, 101, 4026532231, 'systemd-resolve', 41, 'socket', 3, 15, 0], [7345, 7341, 0, 4026531840, 'sshd', 257, 'openat', 4, 3, 2], [7412, 7411, 1001, 4026531840, 'ps', 257, 'openat', 4, 6, 1]])
}
function listeIndir() {
  csvIndir('CyberCloud_olaylar.csv', [['processName', 'eventName', 'eventId', 'userId', 'mountNamespace', 'argsNum', 'returnValue', 'stackDepth', 'kac_kez', 'puan', 'karar', 'supheli_diyen_model', 'isaretli'],
    ...suzulen().map(o => [o.processName, o.eventName, o.eventId, o.userId, o.mountNamespace, o.argsNum, o.returnValue, o.stackDepth, o.n, o.p, supheliMi(o) ? 'supheli' : 'normal', o.oy, A.isaret.has(o.i) ? 'evet' : ''])])
}

function aracTikla(e) {
  const t = s => e.target.closest(s), o = t('[data-olay]')
  if (o && !A.yukleniyor) { A.sorDene = false; olaySec(Number(o.dataset.olay)); if (innerWidth <= 1000 && S.sayfa === 'olaylar') $('ayr')?.scrollIntoView({ behavior: motion() ? 'smooth' : 'auto', block: 'start' }); return }
  if (t('.cip')) { A.tur = t('.cip').dataset.tur; A.adet = 12; aracYenile(); return }
  if (t('[data-hazir]')) { hazirOrnek(t('[data-hazir]').dataset.hazir); return }
  if (t('[data-gorunum]')) { A.sade = t('[data-gorunum]').dataset.gorunum === 'sade'; try { localStorage.setItem('cybercloud-gorunum', A.sade ? 'sade' : 'teknik') } catch (x) { } gorunumYaz(); aracYenile(); return }
  const id = e.target.closest('button')?.id, sec = A.tarama?.olaylar[A.secili]
  if (id === 'hazirla') { Object.assign(A, { yukleniyor: 'hazirla', hata: '' }); aracYenile(); iste({ tur: 'hazirla' }, 'hazirla').then(y => { A.yukleniyor = ''; A.hata = y?.hata || ''; aracYenile() }) }
  else if (id === 'ornekAc') ornekAc()
  else if (id === 'dosyaSec') $('dosya').click()
  else if (id === 'sablon') sablonIndir()
  else if (id === 'listeIndir') listeIndir()
  else if (id === 'dahaFazla') { A.adet += 30; $('tablo').innerHTML = olayTablo(suzulen()) }
  else if (id === 'degistir' && sec) { Object.assign(A, { dene: kopya(sec), deneSonuc: null, deneBekle: false }); git('dene') }
  else if (id === 'modellere' && sec) { A.sorDene = false; git('sor') }
  else if (id === 'benzer' && sec) { Object.assign(A, { surec: sec.processName, tur: 'hepsi', ara: '', hesap: '', adet: 12 }); aracYenile() }
  else if (id === 'isaretle' && sec) { A.isaret.has(sec.i) ? A.isaret.delete(sec.i) : A.isaret.add(sec.i); aracYenile() }
  else if (id === 'deneModeller') { A.sorDene = true; git('sor') }
  else if (id === 'rastgele') { A.sorDene = false; olaySec(Math.floor(Math.random() * A.tarama.olaylar.length)) }
  else if (id === 'sorDegistir') { if (!A.sorDene && sec) Object.assign(A, { dene: kopya(sec), deneSonuc: null, deneBekle: false }); git('dene') }
}
function gorunumYaz() { $('gorunum').innerHTML = [['sade', 'Sade'], ['teknik', 'Teknik']].map(([k, t]) => `<button data-gorunum="${k}" aria-pressed="${A.sade === (k === 'sade')}">${t}</button>`).join('') }
let araBekle = 0
function aracKur() {
  document.addEventListener('click', aracTikla)
  document.addEventListener('keydown', e => { const s = e.target.closest?.('tr[data-olay]'); if (s && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); const i = s.dataset.olay; olaySec(Number(i)); document.querySelector(`tr[data-olay="${i}"]`)?.focus() } })
  document.addEventListener('input', e => {
    if (e.target.id === 'ara') { A.ara = e.target.value; A.adet = 12; clearTimeout(araBekle); araBekle = setTimeout(() => { if ($('hrt')) olaylarParca() }, 160) }
    else if (e.target.dataset.alan && e.target.tagName === 'INPUT') { const el = e.target; clearTimeout(araBekle); araBekle = setTimeout(() => alanDegisti(el), 350) }
  })
  document.addEventListener('change', e => {
    if (e.target.id === 'fSurec') { A.surec = e.target.value; A.adet = 12; olaylarParca() }
    else if (e.target.id === 'fHesap') { A.hesap = e.target.value; A.adet = 12; olaylarParca() }
    else if (e.target.id === 'dosya') { dosyaAc(e.target.files[0]); e.target.value = '' }
    else if (e.target.dataset.alan) { clearTimeout(araBekle); alanDegisti(e.target) }
  })
  document.addEventListener('toggle', e => { if (e.target.id === 'fazla') A.fazla = e.target.open }, true)
  document.addEventListener('dragover', e => { if (S.sayfa === 'olaylar' && H.hazir) e.preventDefault() })
  document.addEventListener('drop', e => { if (S.sayfa === 'olaylar' && H.hazir && e.dataTransfer.files[0]) { e.preventDefault(); dosyaAc(e.dataTransfer.files[0]) } })
  gorunumYaz()
}

let acildi = false
addEventListener('message', e => {
  if (e.source !== window.parent || e.data?.type !== 'streamlit:render') return
  const { veri, durum, yanit } = e.data.args, once = H.hazir
  H = durum; B = durum.bilgi || null
  if (!acildi) {
    acildi = true; document.getElementById('veri').textContent = JSON.stringify(veri)
    const s = document.createElement('script'); s.src = 'app.js'; s.onload = aracKur; document.body.append(s); return
  }
  yanitGeldi(yanit)
  if (!once && H.hazir && typeof S !== 'undefined') aracYenile()
})
gonder('streamlit:componentReady', { apiVersion: 1 })
gonder('streamlit:setFrameHeight', { height: 900 })
