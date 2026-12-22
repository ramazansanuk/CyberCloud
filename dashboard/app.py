from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

BURASI = Path(__file__).resolve().parent
if str(BURASI) not in sys.path:
    sys.path.insert(0, str(BURASI))

import motor
import veri

panel = components.declare_component("cybercloud", path=str(BURASI / "arayuz"))


@st.cache_data(show_spinner=False, ttl=30)
def sonuclar() -> dict:
    return veri.yukle()


@st.cache_resource(show_spinner=False)
def modeller(degisim: float) -> dict | None:
    return motor.yukle()


def paket_al() -> dict | None:
    yol = motor.MODEL_DOSYASI
    return modeller(yol.stat().st_mtime) if yol.is_file() else None


def isle(istek: dict) -> dict:
    try:
        tur = istek.get("tur")
        if tur == "hazirla":
            motor.hazirla()
            return {}
        paket = paket_al()
        if paket is None:
            raise motor.KullaniciHatasi("Modeller henüz hazır değil.")
        if tur == "ornek":
            return {"tarama": motor.ornek_tara(paket)}
        if tur == "dosya":
            return {"tarama": motor.dosya_tara(istek["icerik"], istek["ad"], paket)}
        if tur == "olay":
            return {"olay": motor.olay_incele(istek["olay"], paket)}
        raise motor.KullaniciHatasi("Bilinmeyen istek.")
    except motor.KullaniciHatasi as e:
        return {"hata": str(e)}
    except Exception:
        logging.exception("CyberCloud isteği tamamlanamadı")
        return {"hata": "Beklenmeyen bir hata oluştu. Ayrıntısı uygulamayı açtığın siyah pencerede."}


def main():
    st.set_page_config(page_title="CyberCloud", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")
    st.markdown("""<style>
      header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stSidebar"],
      [data-testid="collapsedControl"], [data-testid="stStatusWidget"], footer {display:none !important}
      .stApp, .main, [data-testid="stAppViewContainer"], [data-testid="stMain"] {overflow:hidden !important; background:#f7f9fc}
      .block-container, [data-testid="stMainBlockContainer"] {padding:0 !important; max-width:none !important}
      [data-testid="stVerticalBlock"] {gap:0 !important}
      [data-stale="true"] {opacity:1 !important}
      iframe {display:block; width:100% !important; height:100vh !important; height:100dvh !important; border:0}
    </style>""", unsafe_allow_html=True)

    durum = {"hazir": False, "veri_var": (motor.KOK / "data" / "processed" / "main.parquet").is_file(), "hata": None}
    try:
        paket = paket_al()
        if paket:
            durum.update(hazir=True, bilgi=motor.acilis_bilgisi(paket))
    except Exception:
        logging.exception("Model dosyası açılamadı")
        durum["hata"] = "Model dosyası açılamadı. Paketleri dashboard/requirements.txt ile kurduğundan emin ol."

    istek = panel(veri=sonuclar(), durum=durum, yanit=st.session_state.get("yanit"), key="cybercloud", default=None)
    if istek and istek.get("no") != st.session_state.get("son"):
        st.session_state.son = istek["no"]
        st.session_state.yanit = {"no": istek["no"], **isle(istek)}
        st.rerun()


if __name__ == "__main__":
    main()
