# -*- coding: utf-8 -*-
"""
RGB/BGB/BG 色域仿真 Web App
============================
启动: streamlit run app.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from core import (
    spectrum_to_xy, spectrum_to_uv, calc_all_gamuts,
    shift_spectrum, GAMUTS_XY, D65_XY, xy_to_uv_arr,
    load_cie2015_10deg_cmf, spectrum_to_xy_10deg,
)
import plotly.graph_objects as go
from plotting import (
    plot_spectrum, plot_chromaticity_xy_combined, plot_chromaticity_uv_combined,
    plot_color_points_compare, plot_color_points_compare_xy,
    plot_gamut_comparison_table, plot_cie1976_uv_colourscience,
)

# ===================== 页面配置 =====================
st.set_page_config(page_title='RGB/BGB 色域仿真', page_icon='🎨',
                   layout='wide', initial_sidebar_state='expanded')

# ===================== 自定义样式 =====================
st.markdown("""
<style>
/* 侧边栏背光类型标签 */
.backlight-badge {
    display: inline-block;
    padding: 4px 16px;
    border-radius: 4px;
    font-weight: bold;
    font-size: 14px;
    color: white;
    margin: 2px 0;
}
.backlight-badge.整机 { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
.backlight-badge.RGB { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
.backlight-badge.BGB { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }
.backlight-badge.BG { background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%); }
.backlight-badge.QD { background: linear-gradient(135deg, #f5af19 0%, #f12711 100%); }
.backlight-badge.其他背光 { background: linear-gradient(135deg, #606c88 0%, #3f4c6b 100%); }

/* R/G/B 通道色块 */
.ch-tag {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 3px;
    font-weight: bold;
    font-size: 12px;
    color: white;
    margin: 1px 2px;
}
.ch-tag.R { background: #e74c3c; }
.ch-tag.G { background: #27ae60; }
.ch-tag.B { background: #2980b9; }
.ch-tag.W { background: #7f8c8d; }
.ch-tag.BR { background: #9b7cb8; }

/* 通道信息行 */
.ch-info-row {
    display: flex;
    gap: 8px;
    margin: 4px 0 8px 0;
}
.ch-info-item {
    flex: 1;
    text-align: center;
    padding: 6px 4px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: bold;
    color: white;
}
.ch-info-item.R { background: rgba(231,76,60,0.25); border: 1px solid #e74c3c; }
.ch-info-item.G { background: rgba(39,174,96,0.25); border: 1px solid #27ae60; }
.ch-info-item.B { background: rgba(41,128,185,0.25); border: 1px solid #2980b9; }
.ch-info-item .peak { font-size: 10px; opacity: 0.8; display: block; margin-top: 2px; }

/* 分区标题 */
.section-title {
    font-size: 13px;
    font-weight: 600;
    color: #ccc;
    padding: 4px 0;
    margin: 8px 0 4px 0;
    border-bottom: 1px solid #444;
}

/* 滑块值显示 */
.stSlider [data-baseweb="thumb"] {
    box-shadow: none;
}
</style>
""", unsafe_allow_html=True)

# ===================== 数据加载 =====================
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

@st.cache_data
def load_csv(name):
    path = os.path.join(DATA_DIR, name)
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_all():
    return {
        'cmf': load_csv('cie1931_cmf.csv'),
        'cmf10': load_csv('cie2015_10deg_cmf.csv'),
        'spectra': {
            '整机': load_csv('spectrum_整机.csv'),
            'RGB': load_csv('spectrum_RGB.csv'),
            'BGB': load_csv('spectrum_BGB.csv'),
            'BG': load_csv('spectrum_BG.csv'),
        },
        'lcm': {
            '整机': load_csv('lcm_spectrum_整机.csv'),
            'RGB': load_csv('lcm_spectrum_RGB.csv'),
            'BGB': load_csv('lcm_spectrum_BGB.csv'),
            'BG': load_csv('lcm_spectrum_BG.csv'),
        },
        'oc': load_csv('oc_spectrum.csv'),
        'qd_blu': load_csv('qd_blu_spectra.csv'),
        'qd_oc': load_csv('qd_oc_spectra.csv'),
    }

data = load_all()

# ===================== 上传文件解析 =====================
def _match_channel(col_name):
    """将列名映射到 W/R/G/B 通道，不区分大小写，支持部分匹配"""
    c = str(col_name).strip().lower()
    # 精确匹配
    if c in ('w', 'white', '白', '白光', 'wrgb_w'):
        return 'W'
    if c in ('r', 'red', '红', '红光', 'wrgb_r'):
        return 'R'
    if c in ('g', 'green', '绿', '绿光', 'wrgb_g'):
        return 'G'
    if c in ('b', 'blue', '蓝', '蓝光', 'wrgb_b'):
        return 'B'
    # 部分匹配 (列名包含关键字)
    if 'white' in c or '白' in c:
        return 'W'
    if 'red' in c or '红' in c:
        return 'R'
    if 'green' in c or '绿' in c:
        return 'G'
    if 'blue' in c or '蓝' in c:
        return 'B'
    return None

def parse_uploaded_csv(uploaded_file):
    """解析用户上传的 CSV/XLSX 文件，返回 DataFrame"""
    if uploaded_file is None:
        return None
    try:
        name = uploaded_file.name.lower()
        if name.endswith('.xlsx') or name.endswith('.xls'):
            df = pd.read_excel(uploaded_file, sheet_name=0)
        else:
            df = pd.read_csv(uploaded_file)
        df.columns = [str(c).strip() for c in df.columns]
        # 丢弃全空列
        df = df.dropna(axis=1, how='all')
        # 自动识别波长列 (优先按列名，其次按数据特征)
        wl_col = None
        for c in df.columns:
            cs = str(c).lower()
            if '波' in cs or 'wavel' in cs or cs in ('wl', 'nm', 'wavelength'):
                wl_col = c
                break
        if wl_col is None:
            # 按数据特征：数值型、范围 300-900、近似等间隔
            for c in df.columns:
                try:
                    vals = pd.to_numeric(df[c], errors='coerce').dropna()
                    if len(vals) >= 10 and vals.min() >= 300 and vals.max() <= 900:
                        wl_col = c
                        break
                except Exception:
                    pass
        if wl_col is None:
            wl_col = df.columns[0]
        df = df.rename(columns={wl_col: 'wavelength'})
        # 清洗数据：将所有非数值列转换为数值，处理格式问题
        for c in df.columns:
            if c != 'wavelength':
                # 尝试转换为数值，处理各种格式问题
                df[c] = pd.to_numeric(df[c], errors='coerce')
        # 清洗波长列：处理格式问题（如 '1.00.0008' -> 1.000008）
        if 'wavelength' in df.columns:
            # 尝试转换为数值
            df['wavelength'] = pd.to_numeric(df['wavelength'], errors='coerce')
            # 如果有NaN，尝试修复格式问题
            if df['wavelength'].isna().any():
                # 对于无法直接转换的值，尝试修复
                def fix_wavelength(val):
                    try:
                        return float(val)
                    except:
                        # 尝试修复格式问题，如 '1.00.0008' -> 1.000008
                        s = str(val)
                        # 移除多余的点号
                        parts = s.split('.')
                        if len(parts) > 2:
                            # 只保留第一个点号，后面的数字拼接
                            fixed = parts[0] + '.' + ''.join(parts[1:])
                            try:
                                return float(fixed)
                            except:
                                return np.nan
                        return np.nan
                df['wavelength'] = df['wavelength'].apply(fix_wavelength)
            # 删除波长列为NaN的行
            df = df.dropna(subset=['wavelength'])
        return df
    except Exception as e:
        st.error(f'文件解析失败: {e}')
        return None

def extract_lcm_channels(backlight_type, oc_df):
    """从内置背光光谱和上传的 OC 频谱计算 LCM 频谱
    LCM_channel = backlight_channel × OC_channel
    返回 DataFrame，包含 R_lcm, G_lcm, B_lcm 列
    """
    spec_df = data['spectra'].get(backlight_type)
    if spec_df is None:
        return None
    wl_spec = spec_df['wavelength'].values.astype(float)
    R_bl = np.nan_to_num(spec_df['R'].values.astype(float), nan=0.0)
    G_bl = np.nan_to_num(spec_df['G'].values.astype(float), nan=0.0)
    B_bl = np.nan_to_num(spec_df['B'].values.astype(float), nan=0.0)

    wl_oc = oc_df['wavelength'].values.astype(float)
    # OC 频谱列名匹配 (不区分大小写)
    col_map = {}
    for c in oc_df.columns:
        ch = _match_channel(c)
        if ch and ch not in col_map:
            col_map[ch] = c
    R_oc = np.nan_to_num(oc_df[col_map['R']].values.astype(float), nan=0.0) if 'R' in col_map else np.zeros_like(wl_oc)
    G_oc = np.nan_to_num(oc_df[col_map['G']].values.astype(float), nan=0.0) if 'G' in col_map else np.zeros_like(wl_oc)
    B_oc = np.nan_to_num(oc_df[col_map['B']].values.astype(float), nan=0.0) if 'B' in col_map else np.zeros_like(wl_oc)

    # 插值 OC 到背光波长网格
    fR = interp1d(wl_oc, R_oc, bounds_error=False, fill_value=0)
    fG = interp1d(wl_oc, G_oc, bounds_error=False, fill_value=0)
    fB = interp1d(wl_oc, B_oc, bounds_error=False, fill_value=0)
    R_oc_interp = fR(wl_spec)
    G_oc_interp = fG(wl_spec)
    B_oc_interp = fB(wl_spec)

    lcm_R = R_bl * R_oc_interp
    lcm_G = G_bl * G_oc_interp
    lcm_B = B_bl * B_oc_interp

    return pd.DataFrame({'R_lcm': lcm_R, 'G_lcm': lcm_G, 'B_lcm': lcm_B})

# ===================== 侧边栏 =====================
with st.sidebar:
    st.title('色域仿真工具')
    st.markdown('---')

    # ---- 背光类型 ----
    st.markdown('<div class="section-title">背光类型</div>', unsafe_allow_html=True)
    backlight_type = st.radio('选择背光架构', ['整机', 'RGB', 'BGB', 'BG', 'QD', '其他背光'],
                              index=0, horizontal=True, label_visibility='collapsed')
    st.markdown(f'<div class="backlight-badge {backlight_type}">{backlight_type}</div>',
                unsafe_allow_html=True)

    st.markdown('---')

    # ---- 默认变量 (其他背光模式使用) ----
    is_other = backlight_type == '其他背光'
    uploaded_file = None
    is_qd = False
    is_rgb_type = False
    is_bgb = False
    is_bg = False
    r_shift = g_shift = b_shift = 0.0
    r_intensity = g_intensity = b_intensity = 1.0
    br_shift = 0.0
    br_intensity = 1.0
    qd_b_peak = 460
    qd_r_peak = 630
    qd_g_peak = 533
    qd_r_ratio = 0.0
    qd_g_ratio = 0.0
    qd_b_ratio = 1.0

    # ---- 其他背光: 荧光粉&QD调配参数 ----
    if is_other:
        st.markdown('<div class="section-title">荧光粉 & QD 调配</div>', unsafe_allow_html=True)
        # B: Blue LED
        st.markdown('<div style="color:#6666ff;font-size:11px;font-weight:bold">B — 蓝色 LED</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            other_b_peak = st.number_input('B 峰值 (nm)', 440, 465, 460, 1, key='other_b_peak')
        with c2:
            other_b_ratio = st.number_input('B 配比', 0.0, 3.0, 1.0, 0.01, key='other_b_ratio')
        # R: KSF
        st.markdown('<div style="color:#ff6666;font-size:11px;font-weight:bold">R — KSF (红色荧光粉)</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            other_r_peak = st.number_input('R 峰值 (nm)', 624, 715, 631, 1, key='other_r_peak')
        with c2:
            other_r_ratio = st.number_input('R 配比', 0.0, 3.0, 1.18, 0.01, key='other_r_ratio')
        # G: β-Sialon
        st.markdown('<div style="color:#66ff66;font-size:11px;font-weight:bold">G — β-Sialon (绿色荧光粉)</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            other_g_peak = st.number_input('G 峰值 (nm)', 480, 560, 540, 1, key='other_g_peak')
        with c2:
            other_g_ratio = st.number_input('G 配比', 0.0, 3.0, 1.12, 0.01, key='other_g_ratio')
        # Y: 氮化物
        st.markdown('<div style="color:#cccc00;font-size:11px;font-weight:bold">Y — 氮化物 (黄色荧光粉)</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            other_y_peak = st.number_input('Y 峰值 (nm)', 530, 590, 550, 1, key='other_y_peak')
        with c2:
            other_y_ratio = st.number_input('Y 配比', 0.0, 3.0, 0.0, 0.01, key='other_y_ratio')
        st.markdown(f'''
        <div class="ch-info-row">
            <div class="ch-info-item B" style="font-size:10px">B {other_b_peak}nm {other_b_ratio:.2f}x</div>
            <div class="ch-info-item R" style="font-size:10px">R {other_r_peak}nm {other_r_ratio:.2f}x</div>
            <div class="ch-info-item G" style="font-size:10px">G {other_g_peak}nm {other_g_ratio:.2f}x</div>
            <div class="ch-info-item" style="font-size:10px;background:rgba(204,204,0,0.25);border:1px solid #cccc00;color:white">Y {other_y_peak}nm {other_y_ratio:.2f}x</div>
        </div>
        ''', unsafe_allow_html=True)

        uploaded_file = st.file_uploader('上传 OC 穿透频谱 (CSV/XLSX)',
                                          type=['csv', 'xlsx'],
                                          help='需要包含 wavelength, W, R, G, B 列；自动识别 W/R/G/B 光谱')

        st.markdown('---')

    if not is_other:
        # ---- 背光类型标记 ----
        is_rgb_type = backlight_type in ('RGB',)
        is_bgb = backlight_type == 'BGB'
        is_bg = backlight_type == 'BG'
        is_qd = backlight_type == 'QD'

        # ---- 背光光谱 + 调节峰值波长 ----
        spec_info = data['spectra'].get(backlight_type) if not is_qd else None

        if is_qd:
            st.markdown('<div class="section-title">QD 背光参数</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                qd_b_peak = st.number_input('B 峰值 (nm)', 440, 480, 460, 1,
                                              help='蓝色 LED 峰值波长')
            with c2:
                qd_r_peak = st.number_input('QD-R 波长 (nm)', 600, 660, 630, 1,
                                              help='QD 红色量子点峰值波长')
            with c3:
                qd_g_peak = st.number_input('QD-G 波长 (nm)', 510, 560, 533, 1,
                                              help='QD 绿色量子点峰值波长')
            c4, c5, c6 = st.columns(3)
            with c4:
                qd_b_ratio = st.number_input('B 配比', 0.0, 2.0, 1.0, 0.01,
                                               help='蓝色 LED 强度配比')
            with c5:
                qd_r_ratio = st.number_input('QD-R 配比', 0.0, 2.0, 0.0, 0.01,
                                               help='QD 红色量子点强度配比')
            with c6:
                qd_g_ratio = st.number_input('QD-G 配比', 0.0, 2.0, 0.0, 0.01,
                                               help='QD 绿色量子点强度配比')
            st.markdown(f'''
            <div class="ch-info-row">
                <div class="ch-info-item B">B {qd_b_peak}nm<span class="peak">{qd_b_ratio:.2f}x</span></div>
                <div class="ch-info-item" style="background:rgba(245,175,25,0.25);border:1px solid #f5af19;color:white">QD-R {qd_r_peak}nm<span class="peak">{qd_r_ratio:.2f}x</span></div>
                <div class="ch-info-item G">QD-G {qd_g_peak}nm<span class="peak">{qd_g_ratio:.2f}x</span></div>
            </div>
            ''', unsafe_allow_html=True)
            r_intensity = g_intensity = b_intensity = 1.0
            r_shift = g_shift = b_shift = 0.0

        elif spec_info is not None:
            st.markdown('<div class="section-title">背光光谱 / 调节峰值波长</div>', unsafe_allow_html=True)
            wl_info = spec_info['wavelength'].values.astype(float)
            peak_r = int(wl_info[np.argmax(spec_info['R'].values)])
            peak_g = int(wl_info[np.argmax(spec_info['G'].values)])
            peak_b = int(wl_info[np.argmax(spec_info['B'].values)])

            if is_bgb:
                r_shift = 0.0
                st.markdown(f'<div style="font-size:11px;color:#888;margin-bottom:4px">R: 631nm (固定波长)</div>',
                            unsafe_allow_html=True)
                c1, c2, c3 = st.columns(3)
                with c1:
                    g_shift = st.number_input('G偏移', -15.0, 15.0, 0.0, 0.5)
                with c2:
                    br_shift = st.number_input('B_R偏移', -15.0, 15.0, 0.0, 0.5,
                                               help='B_R 通道波长偏移')
                with c3:
                    b_shift = st.number_input('B偏移', -15.0, 15.0, 0.0, 0.5)
                g_shifted = peak_g + int(g_shift)
                peak_br = int(wl_info[np.argmax(spec_info['R'].values)])
                br_shifted = peak_br + int(br_shift)
                b_shifted = peak_b + int(b_shift)
                g_delta = f'{int(g_shift):+d}' if g_shift != 0 else ''
                br_delta = f'{int(br_shift):+d}' if br_shift != 0 else ''
                b_delta = f'{int(b_shift):+d}' if b_shift != 0 else ''
                st.markdown(f'''
                <div class="ch-info-row">
                    <div class="ch-info-item G">{peak_g} → {g_shifted}nm{'<span class="peak">' + g_delta + '</span>' if g_delta else ''}</div>
                    <div class="ch-info-item" style="background:rgba(155,124,184,0.25);border:1px solid #9b7cb8;color:white">{peak_br} → {br_shifted}nm{'<span class="peak">' + br_delta + '</span>' if br_delta else ''}</div>
                    <div class="ch-info-item B">{peak_b} → {b_shifted}nm{'<span class="peak">' + b_delta + '</span>' if b_delta else ''}</div>
                </div>
                ''', unsafe_allow_html=True)
            elif is_bg:
                r_shift = 0.0
                st.markdown(f'<div style="font-size:11px;color:#888;margin-bottom:4px">R: {peak_r}nm (固定)</div>',
                            unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                with c1:
                    g_shift = st.number_input('G偏移', -15.0, 15.0, 0.0, 0.5)
                with c2:
                    b_shift = st.number_input('B偏移', -15.0, 15.0, 0.0, 0.5)
                g_shifted = peak_g + int(g_shift)
                b_shifted = peak_b + int(b_shift)
                g_delta = f'{int(g_shift):+d}' if g_shift != 0 else ''
                b_delta = f'{int(b_shift):+d}' if b_shift != 0 else ''
                st.markdown(f'''
                <div class="ch-info-row">
                    <div class="ch-info-item G">{peak_g} → {g_shifted}nm{'<span class="peak">' + g_delta + '</span>' if g_delta else ''}</div>
                    <div class="ch-info-item B">{peak_b} → {b_shifted}nm{'<span class="peak">' + b_delta + '</span>' if b_delta else ''}</div>
                </div>
                ''', unsafe_allow_html=True)
            else:
                c1, c2, c3 = st.columns(3)
                with c1:
                    r_shift = st.number_input('R偏移', -15.0, 15.0, 0.0, 0.5,
                                               help='正值=红移, 负值=蓝移')
                with c2:
                    g_shift = st.number_input('G偏移', -15.0, 15.0, 0.0, 0.5)
                with c3:
                    b_shift = st.number_input('B偏移', -15.0, 15.0, 0.0, 0.5)
                r_shifted = peak_r + int(r_shift)
                g_shifted = peak_g + int(g_shift)
                b_shifted = peak_b + int(b_shift)
                r_delta = f'{int(r_shift):+d}' if r_shift != 0 else ''
                g_delta = f'{int(g_shift):+d}' if g_shift != 0 else ''
                b_delta = f'{int(b_shift):+d}' if b_shift != 0 else ''
                st.markdown(f'''
                <div class="ch-info-row">
                    <div class="ch-info-item R">{peak_r} → {r_shifted}nm{'<span class="peak">' + r_delta + '</span>' if r_delta else ''}</div>
                    <div class="ch-info-item G">{peak_g} → {g_shifted}nm{'<span class="peak">' + g_delta + '</span>' if g_delta else ''}</div>
                    <div class="ch-info-item B">{peak_b} → {b_shifted}nm{'<span class="peak">' + b_delta + '</span>' if b_delta else ''}</div>
                </div>
                ''', unsafe_allow_html=True)

        st.markdown('---')

        # ---- 调节光谱强度 ----
        if not is_qd:
            st.markdown('<div class="section-title">调节光谱强度</div>', unsafe_allow_html=True)
        if is_qd:
            pass
        elif is_bgb:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                r_intensity = st.number_input('R', 0.0, 3.0, 1.0, 0.05, help='R 通道强度倍率')
            with c2:
                g_intensity = st.number_input('G', 0.0, 3.0, 1.0, 0.05, help='G 通道强度倍率')
            with c3:
                br_intensity = st.number_input('B_R', 0.0, 3.0, 1.0, 0.05, help='B_R 通道强度倍率')
            with c4:
                b_intensity = st.number_input('B', 0.0, 3.0, 1.0, 0.05, help='B 通道强度倍率')
            st.markdown(f'''
            <div class="ch-info-row" style="margin-top:-8px">
                <div class="ch-info-item R" style="font-size:11px">{r_intensity:.2f}x</div>
                <div class="ch-info-item G" style="font-size:11px">{g_intensity:.2f}x</div>
                <div class="ch-info-item" style="font-size:11px;background:rgba(155,124,184,0.3);border:1px solid #9b7cb8;color:white">{br_intensity:.2f}x</div>
                <div class="ch-info-item B" style="font-size:11px">{b_intensity:.2f}x</div>
            </div>
            ''', unsafe_allow_html=True)
        elif is_bg:
            c1, c2, c3 = st.columns(3)
            with c1:
                r_intensity = st.number_input('R', 0.0, 3.0, 1.0, 0.05, help='R 通道强度倍率')
            with c2:
                g_intensity = st.number_input('G', 0.0, 3.0, 1.0, 0.05, help='G 通道强度倍率')
            with c3:
                b_intensity = st.number_input('B', 0.0, 3.0, 1.0, 0.05, help='B 通道强度倍率')
            st.markdown(f'''
            <div class="ch-info-row" style="margin-top:-8px">
                <div class="ch-info-item R" style="font-size:11px">{r_intensity:.2f}x</div>
                <div class="ch-info-item G" style="font-size:11px">{g_intensity:.2f}x</div>
                <div class="ch-info-item B" style="font-size:11px">{b_intensity:.2f}x</div>
            </div>
            ''', unsafe_allow_html=True)
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                r_intensity = st.number_input('R', 0.0, 3.0, 1.0, 0.05, help='红光强度倍率')
            with c2:
                g_intensity = st.number_input('G', 0.0, 3.0, 1.0, 0.05, help='绿光强度倍率')
            with c3:
                b_intensity = st.number_input('B', 0.0, 3.0, 1.0, 0.05, help='蓝光强度倍率')
            st.markdown(f'''
            <div class="ch-info-row" style="margin-top:-8px">
                <div class="ch-info-item R" style="font-size:11px">{r_intensity:.2f}x</div>
                <div class="ch-info-item G" style="font-size:11px">{g_intensity:.2f}x</div>
                <div class="ch-info-item B" style="font-size:11px">{b_intensity:.2f}x</div>
            </div>
            ''', unsafe_allow_html=True)

        # ---- 文件上传 ----
        st.markdown('<div class="section-title">数据输入</div>', unsafe_allow_html=True)

        if is_qd:
            uploaded_file = st.file_uploader('上传 OC 穿透频谱 (CSV/XLSX, 可选)',
                                              type=['csv', 'xlsx'],
                                              help='需要包含 wavelength, R, G, B 列；不上传则使用内置 QD OC 频谱')
        elif backlight_type == '整机':
            uploaded_file = st.file_uploader('上传 R/G/B 光谱 (CSV/XLSX)',
                                              type=['csv', 'xlsx'],
                                              help='需要包含 wavelength, R, G, B 列')
        else:
            uploaded_file = st.file_uploader('上传 OC 穿透频谱 (CSV/XLSX)',
                                              type=['csv', 'xlsx'],
                                              help='需要包含 wavelength, W, R, G, B 列；自动识别 W/R/G/B 光谱')


# ===================== 其他背光: 直接显示对比表格 =====================
if is_other:
    from core import load_blu_spectra, analyze_oc_spectrum, BACKLIGHT_NAMES, BACKLIGHT_TYPES
    from scipy.interpolate import interp1d as _i1d_other

    oc_ready = False
    # 优先使用上传的 OC 文件，否则用内置 OC 数据
    if uploaded_file is not None:
        oc_raw = parse_uploaded_csv(uploaded_file)
        if oc_raw is not None:
            col_map = {}
            for c in oc_raw.columns:
                ch = _match_channel(c)
                if ch and ch not in col_map:
                    col_map[ch] = c
            if not col_map:
                data_cols = [c for c in oc_raw.columns if c != 'wavelength']
                ch_names = ['R', 'G', 'B', 'W']
                for i, ch in enumerate(ch_names[:len(data_cols)]):
                    col_map[ch] = data_cols[i]
            wl_oc = oc_raw['wavelength'].values.astype(float)
            oc_channels = {}
            for ch in ['W', 'R', 'G', 'B']:
                if ch in col_map:
                    oc_channels[ch] = np.nan_to_num(
                        oc_raw[col_map[ch]].values.astype(float), nan=0.0)
                else:
                    oc_channels[ch] = np.zeros_like(wl_oc)
            oc_ready = True
            uploaded_oc_df = pd.DataFrame({'wavelength': wl_oc})
            for ch in ['W', 'R', 'G', 'B']:
                if ch in oc_channels:
                    uploaded_oc_df[ch] = oc_channels[ch]
    if not oc_ready and data['oc'] is not None:
        oc_raw = data['oc']
        col_map = {}
        for c in oc_raw.columns:
            ch = _match_channel(c)
            if ch and ch not in col_map:
                col_map[ch] = c
        wl_oc = oc_raw['wavelength'].values.astype(float)
        oc_channels = {}
        for ch in ['W', 'R', 'G', 'B']:
            if ch in col_map:
                oc_channels[ch] = np.nan_to_num(
                    oc_raw[col_map[ch]].values.astype(float), nan=0.0)
            else:
                oc_channels[ch] = np.zeros_like(wl_oc)
        oc_ready = True
        uploaded_oc_df = pd.DataFrame({'wavelength': wl_oc})
        for ch in ['W', 'R', 'G', 'B']:
            if ch in oc_channels:
                uploaded_oc_df[ch] = oc_channels[ch]

    # 设置默认变量
    R_raw = np.zeros(401)
    G_raw = np.zeros(401)
    B_raw = np.zeros(401)
    R_opt = np.zeros(401)
    G_opt = np.zeros(401)
    B_opt = np.zeros(401)
    has_lcm = False
    wl_lcm_override = None
    _r_shift_eff = 0
    _r_int_eff = 1.0
    has_change = False

    if not oc_ready:
        st.info('OC 频谱数据缺失，无法计算背光对比')
    else:
        data_dir = os.path.join(os.path.dirname(__file__), 'data')
        blu_wl, blu_data = load_blu_spectra(data_dir)
        cmf_df_oc = pd.read_csv(os.path.join(data_dir, 'cie1931_cmf.csv'))
        cmf_oc = cmf_df_oc[['wavelength', 'x_bar', 'y_bar', 'z_bar']].values

        results_oc = analyze_oc_spectrum(wl_oc, oc_channels, cmf_oc, blu_data)

        def _shift_spec(wl, spec, shift_nm):
            f = _i1d_other(wl, spec, kind='cubic', bounds_error=False, fill_value=0)
            return f(wl - shift_nm)

        B_led = blu_data.get('B_LED', np.zeros_like(blu_wl))
        KSF_spec = blu_data.get('KSF', np.zeros_like(blu_wl))
        BetaSialon_spec = blu_data.get('BetaSialon', np.zeros_like(blu_wl))
        Nitride_spec = blu_data.get('Nitride', np.zeros_like(blu_wl))

        _b_base_peak = blu_wl[np.argmax(B_led)] if np.max(B_led) > 0 else 460
        _r_base_peak = blu_wl[np.argmax(KSF_spec)] if np.max(KSF_spec) > 0 else 631
        _g_base_peak = blu_wl[np.argmax(BetaSialon_spec)] if np.max(BetaSialon_spec) > 0 else 540
        _y_base_peak = blu_wl[np.argmax(Nitride_spec)] if np.max(Nitride_spec) > 0 else 550

        B_shifted = _shift_spec(blu_wl, B_led, other_b_peak - _b_base_peak) * other_b_ratio
        R_shifted = _shift_spec(blu_wl, KSF_spec, other_r_peak - _r_base_peak) * other_r_ratio
        G_shifted = _shift_spec(blu_wl, BetaSialon_spec, other_g_peak - _g_base_peak) * other_g_ratio
        Y_shifted = _shift_spec(blu_wl, Nitride_spec, other_y_peak - _y_base_peak) * other_y_ratio
        custom_blu = B_shifted + R_shifted + G_shifted + Y_shifted

        # 自定义 BLU 单独分析
        blu_data_custom = dict(blu_data)
        blu_data_custom['Custom'] = custom_blu
        _orig_bt = list(BACKLIGHT_TYPES)
        BACKLIGHT_TYPES.append('Custom')
        BACKLIGHT_NAMES['Custom'] = '自定义调配'
        results_all = analyze_oc_spectrum(wl_oc, oc_channels, cmf_oc, blu_data_custom)
        BACKLIGHT_TYPES.clear()
        BACKLIGHT_TYPES.extend(_orig_bt)
        del BACKLIGHT_NAMES['Custom']
        results_custom = results_all['Custom']

        # ---- 静态色域计算 ----
        wl_cmf = cmf_oc[:, 0]
        f_custom = _i1d_other(blu_wl, custom_blu, bounds_error=False, fill_value=0)
        custom_blu_cmf = f_custom(wl_cmf)

        static_xy = {}
        static_uv = {}
        for ch_name, oc_key in [('W', 'W'), ('R', 'R'), ('G', 'G'), ('B', 'B')]:
            if oc_key in oc_channels:
                f_oc = _i1d_other(wl_oc, oc_channels[oc_key], bounds_error=False, fill_value=0)
                oc_cmf = f_oc(wl_cmf)
                lcm_ch = custom_blu_cmf * oc_cmf
            else:
                lcm_ch = np.zeros_like(wl_cmf)
            X = np.dot(lcm_ch, cmf_oc[:, 1])
            Y = np.dot(lcm_ch, cmf_oc[:, 2])
            Z = np.dot(lcm_ch, cmf_oc[:, 3])
            s = X + Y + Z
            if s > 1e-12:
                static_xy[ch_name] = (X / s, Y / s)
            else:
                static_xy[ch_name] = (0.0, 0.0)
            d = X + 15 * Y + 3 * Z
            if d > 1e-12:
                static_uv[ch_name] = (4 * X / d, 9 * Y / d)
            else:
                static_uv[ch_name] = (0.0, 0.0)

        static_rgb_tri_xy = np.array([static_xy['R'], static_xy['G'], static_xy['B']])
        static_rgb_tri_uv = np.array([static_uv['R'], static_uv['G'], static_uv['B']])
        static_gamuts = calc_all_gamuts(static_rgb_tri_xy, static_rgb_tri_uv)

    # ---- 色点表格 ----
    row_colors = {
        'W': {'bg': '#444444', 'text': '#FFFFFF'},
        'R': {'bg': '#661111', 'text': '#FF6666'},
        'G': {'bg': '#116611', 'text': '#66FF66'},
        'B': {'bg': '#111166', 'text': '#6666FF'},
    }

    def _colorpt_table(xy_dict, uv_dict):
        html = '<table style="border-collapse:collapse;width:100%;font-family:monospace;font-size:13px">'
        html += '<tr style="background:#333;color:#fff">'
        html += '<th style="padding:5px 8px;border:1px solid #555;text-align:center">通道</th>'
        html += '<th style="padding:5px 8px;border:1px solid #555;text-align:center">x</th>'
        html += '<th style="padding:5px 8px;border:1px solid #555;text-align:center">y</th>'
        html += '</tr>'
        for ch in ['W', 'R', 'G', 'B']:
            rc = row_colors[ch]
            x, y = xy_dict[ch]
            html += f'<tr style="background:{rc["bg"]};color:{rc["text"]}">'
            html += f'<td style="padding:5px 8px;border:1px solid #555;font-weight:bold;text-align:center">{ch}</td>'
            html += f'<td style="padding:5px 8px;border:1px solid #555;text-align:center">{x:.4f}</td>'
            html += f'<td style="padding:5px 8px;border:1px solid #555;text-align:center">{y:.4f}</td>'
            html += '</tr>'
        html += '</table>'
        return html

    st.subheader('中心色坐标对比')
    display_names = dict(BACKLIGHT_NAMES)

    # 预设背光 — 分两行显示，每行3个
    row1_types = BACKLIGHT_TYPES[:3]
    row2_types = BACKLIGHT_TYPES[3:]
    cols1 = st.columns(3)
    for i, bt in enumerate(row1_types):
        with cols1[i]:
            st.markdown(f'**{display_names[bt]}**', unsafe_allow_html=True)
            st.markdown(_colorpt_table(results_oc[bt]['xy'], results_oc[bt]['uv']), unsafe_allow_html=True)
    if row2_types:
        cols2 = st.columns(len(row2_types))
        for i, bt in enumerate(row2_types):
            with cols2[i]:
                st.markdown(f'**{display_names[bt]}**', unsafe_allow_html=True)
                st.markdown(_colorpt_table(results_oc[bt]['xy'], results_oc[bt]['uv']), unsafe_allow_html=True)

    # 自定义调配 — 静态 & 动态 并排
    st.markdown('---')
    st.markdown('**自定义调配 — 色点坐标**', unsafe_allow_html=True)
    st.markdown(_colorpt_table(static_xy, static_uv), unsafe_allow_html=True)

    # ---- 与 Tab 4 一致的色域指标表格 ----
    def _pct_color(pct):
        t = max(0.0, min(1.0, (pct - 80) / 100))
        r = int(255 + (26 - 255) * t)
        g = int(255 + (100 - 255) * t)
        b = int(255 + (118 - 255) * t)
        bg = f'#{r:02x}{g:02x}{b:02x}'
        fg = 'white' if t > 0.55 else '#333'
        return bg, fg

    gamut_order = ['NTSC', 'BT709', 'DCI-P3', 'Adobe RGB', 'REC.2020']
    gamut_display = {
        'NTSC': 'NTSC', 'BT709': 'BT709\nsRGB', 'DCI-P3': 'DCI-P3',
        'Adobe RGB': 'Adobe\nRGB', 'REC.2020': 'REC.2020',
    }

    def _gamut_table(bt_name, gamuts):
        def cell(val, pct):
            bg, fg = _pct_color(pct)
            return f'<td style="padding:4px 6px;border:1px solid #999;text-align:center;background:{bg};color:{fg};font-weight:bold;font-size:12px">{val}</td>'

        html = '<table style="border-collapse:collapse;width:100%;font-family:Arial,sans-serif;font-size:12px">'
        html += '<tr style="background:#4472c4;color:white">'
        html += '<th style="padding:5px;border:1px solid #999;text-align:center">色域(Color Gamut)</th>'
        html += '<th style="padding:5px;border:1px solid #999;text-align:center">CIE1931 xy</th>'
        html += '<th style="padding:5px;border:1px solid #999;text-align:center">CIE1976 u\'v\'</th>'
        html += '</tr>'
        metrics_map = [
            ('Area', 'coverage_xy', 'coverage_uv'),
            ('Overlap', 'overlap_xy', 'overlap_uv'),
        ]
        for gname in gamut_order:
            r = gamuts[gname]
            for mshort, k_xy, k_uv in metrics_map:
                v_xy = r[k_xy] * 100
                v_uv = r[k_uv] * 100
                label = f'{gname}({mshort})'
                html += '<tr>'
                html += f'<td style="padding:4px 6px;border:1px solid #999;text-align:left;background:#e8e8e8;font-weight:bold;font-size:12px">{label}</td>'
                html += cell(f'{v_xy:.2f}%', v_xy)
                html += cell(f'{v_uv:.2f}%', v_uv)
                html += '</tr>'
        html += '</table>'
        return html

    st.subheader('色域覆盖率分析')
    # 预设背光 — 分两行
    gamut_row1 = BACKLIGHT_TYPES[:3]
    gamut_row2 = BACKLIGHT_TYPES[3:]
    gc1 = st.columns(3)
    for i, bt in enumerate(gamut_row1):
        with gc1[i]:
            st.markdown(f'**{display_names[bt]}**', unsafe_allow_html=True)
            st.markdown(_gamut_table(display_names[bt], results_oc[bt]['gamuts']), unsafe_allow_html=True)
    if gamut_row2:
        gc2 = st.columns(len(gamut_row2))
        for i, bt in enumerate(gamut_row2):
            with gc2[i]:
                st.markdown(f'**{display_names[bt]}**', unsafe_allow_html=True)
                st.markdown(_gamut_table(display_names[bt], results_oc[bt]['gamuts']), unsafe_allow_html=True)

    # 自定义调配
    st.markdown('---')
    st.markdown('**自定义调配 — 色域指标**', unsafe_allow_html=True)
    st.markdown(_gamut_table('自定义调配', static_gamuts), unsafe_allow_html=True)

# ===================== 数据准备 =====================
if data['cmf'] is None:
    st.error('CMF 数据文件缺失，请运行 extract_data.py')
    st.stop()

cmf = data['cmf'][['x_bar', 'y_bar', 'z_bar']].values
wl = data['cmf']['wavelength'].values.astype(float)

# CIE 2015 10° CMF
cmf10 = data['cmf10'][['x_bar', 'y_bar', 'z_bar']].values if data['cmf10'] is not None else None
wl10 = data['cmf10']['wavelength'].values.astype(float) if data['cmf10'] is not None else None

# LCM 频谱 (用于色点精确计算)
# 优先使用上传的文件计算 LCM，否则用内置数据
uploaded_lcm_df = None
uploaded_oc_df = None

# QD 模式: 用从 V7.2 Excel 背光频谱库 提取的原始光谱
# R=KSF(631nm), G=β-Sialon(535nm), B=Blue LED(448nm), QD-R(634nm), QD-G(536nm)
if is_qd:
    if data['qd_blu'] is not None:
        qd_blu_df = data['qd_blu']
        wl_qd = qd_blu_df['wavelength'].values.astype(float)

        # 原始基础光谱 (从 V7.2 背光频谱库 提取)
        B_base = qd_blu_df['B'].values.astype(float)     # Blue LED, 原始峰 448nm
        R_base = qd_blu_df['R'].values.astype(float)     # KSF, 原始峰 631nm
        G_base = qd_blu_df['G'].values.astype(float)     # β-Sialon, 原始峰 535nm
        QDR_base = qd_blu_df['QD_R'].values.astype(float) if 'QD_R' in qd_blu_df.columns else np.zeros_like(wl_qd)
        QDG_base = qd_blu_df['QD_G'].values.astype(float) if 'QD_G' in qd_blu_df.columns else np.zeros_like(wl_qd)

        # 原始峰值 (背光频谱库中的值)
        _b_peak_base = 448.0
        _r_peak_base = 631.0
        _g_peak_base = 535.0
        _qdr_peak_base = 634.0
        _qdg_peak_base = 536.0

        def _shift_spectrum(wl_arr, spec, shift_nm):
            if abs(shift_nm) < 0.5:
                return spec
            from scipy.interpolate import interp1d as _i1d
            f = _i1d(wl_arr, spec, kind='cubic', bounds_error=False, fill_value=0)
            return f(wl_arr - shift_nm)

        # 偏移并缩放各分量
        B_raw = _shift_spectrum(wl_qd, B_base, qd_b_peak - _b_peak_base)
        # QD 模式: KSF(R) 和 β-Sialon(G) 配比为 0 (与 Excel 一致)
        R_raw = np.zeros_like(wl_qd)
        G_raw = np.zeros_like(wl_qd)

        # QD-R / QD-G: 用户可调峰值波长和配比
        QD_R_raw = _shift_spectrum(wl_qd, QDR_base, qd_r_peak - _qdr_peak_base)
        QD_G_raw = _shift_spectrum(wl_qd, QDG_base, qd_g_peak - _qdg_peak_base)

        # 将 QD-R / QD-G 赋值给 R/G 通道 (不含配比, 用于 LCM 色域计算)
        R_raw = QD_R_raw.copy()
        G_raw = QD_G_raw.copy()

        # BLU W = Blue LED*配比 + QD-R*配比 + QD-G*配比 (白点含配比)
        BLU_W = B_raw * qd_b_ratio + QD_R_raw * qd_r_ratio + QD_G_raw * qd_g_ratio

        # OC 频谱: 优先使用上传的文件，否则用内置 QD OC 频谱
        uploaded_oc_raw = parse_uploaded_csv(uploaded_file) if uploaded_file is not None else None
        if uploaded_oc_raw is not None:
            col_map_up = {}
            for c in uploaded_oc_raw.columns:
                ch = _match_channel(c)
                if ch and ch not in col_map_up:
                    col_map_up[ch] = c
            wl_oc_up = uploaded_oc_raw['wavelength'].values.astype(float)
            fR_oc_up = interp1d(wl_oc_up,
                                np.nan_to_num(uploaded_oc_raw[col_map_up['R']].values.astype(float), nan=0.0) if 'R' in col_map_up else np.zeros_like(wl_oc_up),
                                bounds_error=False, fill_value=0)
            fG_oc_up = interp1d(wl_oc_up,
                                np.nan_to_num(uploaded_oc_raw[col_map_up['G']].values.astype(float), nan=0.0) if 'G' in col_map_up else np.zeros_like(wl_oc_up),
                                bounds_error=False, fill_value=0)
            fB_oc_up = interp1d(wl_oc_up,
                                np.nan_to_num(uploaded_oc_raw[col_map_up['B']].values.astype(float), nan=0.0) if 'B' in col_map_up else np.zeros_like(wl_oc_up),
                                bounds_error=False, fill_value=0)
            fW_oc_up = interp1d(wl_oc_up,
                                np.nan_to_num(uploaded_oc_raw[col_map_up['W']].values.astype(float)
                                              if 'W' in col_map_up else np.ones_like(wl_oc_up), nan=1.0),
                                bounds_error=False, fill_value=1.0)
            lcm_df = pd.DataFrame({
                'W_lcm': BLU_W * fW_oc_up(wl_qd),
                'R_lcm': BLU_W * fR_oc_up(wl_qd),
                'G_lcm': BLU_W * fG_oc_up(wl_qd),
                'B_lcm': BLU_W * fB_oc_up(wl_qd),
            })
            st.info('使用上传的 OC 穿透频谱')
        elif data['qd_oc'] is not None:
            qd_oc_df = data['qd_oc']
            fR_oc = interp1d(qd_oc_df['wavelength'].values, qd_oc_df['R'].values.astype(float),
                             bounds_error=False, fill_value=0)
            fG_oc = interp1d(qd_oc_df['wavelength'].values, qd_oc_df['G'].values.astype(float),
                             bounds_error=False, fill_value=0)
            fB_oc = interp1d(qd_oc_df['wavelength'].values, qd_oc_df['B'].values.astype(float),
                             bounds_error=False, fill_value=0)
            # OC W 通道: 若有 W 列则使用, 否则默认为 1.0
            if 'W' in qd_oc_df.columns:
                fW_oc = interp1d(qd_oc_df['wavelength'].values, qd_oc_df['W'].values.astype(float),
                                 bounds_error=False, fill_value=1.0)
            else:
                fW_oc = lambda x: np.ones_like(x)
            lcm_df = pd.DataFrame({
                'W_lcm': BLU_W * fW_oc(wl_qd),
                'R_lcm': BLU_W * fR_oc(wl_qd),
                'G_lcm': BLU_W * fG_oc(wl_qd),
                'B_lcm': BLU_W * fB_oc(wl_qd),
            })
        else:
            st.warning('QD OC 频谱数据缺失')
            lcm_df = None

        has_lcm = lcm_df is not None
    else:
        has_lcm = False
        B_raw = np.zeros_like(wl)
        R_raw = np.zeros_like(wl)
        G_raw = np.zeros_like(wl)

    # QD 模式: R/G/B 已是原始光谱, 应用 QD 配比调节
    R_opt = R_raw * qd_r_ratio
    G_opt = G_raw * qd_g_ratio
    B_opt = B_raw * qd_b_ratio
    _r_shift_eff = 0
    _r_int_eff = 1.0
    wl_lcm_override = wl  # LCM 波长与 CMF 一致
    has_change = (qd_r_ratio != 0.0 or qd_g_ratio != 0.0 or qd_b_ratio != 1.0 or
                  qd_r_peak != 630 or qd_g_peak != 533 or qd_b_peak != 460)

elif uploaded_file is not None:
    uploaded_raw = parse_uploaded_csv(uploaded_file)
    if uploaded_raw is not None:
        if backlight_type == '整机':
            # 整机模式：上传的 CSV 直接作为 LCM 数据
            # 需要 R_lcm, G_lcm, B_lcm 列
            col_map = {}
            for c in uploaded_raw.columns:
                cu = c.upper()
                if 'R' in cu and 'LCM' not in cu:
                    col_map['R_lcm'] = c
                elif 'G' in cu and 'LCM' not in cu:
                    col_map['G_lcm'] = c
                elif 'B' in cu and 'LCM' not in cu:
                    col_map['B_lcm'] = c
            if len(col_map) == 3:
                uploaded_lcm_df = pd.DataFrame({
                    'R_lcm': uploaded_raw[col_map['R_lcm']].values,
                    'G_lcm': uploaded_raw[col_map['G_lcm']].values,
                    'B_lcm': uploaded_raw[col_map['B_lcm']].values,
                })
                # 调试信息
                st.write('**调试信息 - 整机模式上传数据:**')
                st.write(f'列映射: {col_map}')
                st.write(f'R列范围: {uploaded_raw[col_map["R_lcm"]].min():.6f} ~ {uploaded_raw[col_map["R_lcm"]].max():.6f}')
                st.write(f'G列范围: {uploaded_raw[col_map["G_lcm"]].min():.6f} ~ {uploaded_raw[col_map["G_lcm"]].max():.6f}')
                st.write(f'B列范围: {uploaded_raw[col_map["B_lcm"]].min():.6f} ~ {uploaded_raw[col_map["B_lcm"]].max():.6f}')
                st.write(f'波长范围: {uploaded_raw["wavelength"].min():.1f} ~ {uploaded_raw["wavelength"].max():.1f}')
                st.write(f'数据形状: {uploaded_raw.shape}')
                st.dataframe(uploaded_raw.head(10))
            else:
                st.warning(f'上传文件缺少 R/G/B 列，无法作为 LCM 数据。找到列: {list(uploaded_raw.columns)}')
        else:
            # RGB/BGB/BG 模式：上传的 CSV 作为 OC 穿透频谱
            uploaded_oc_df = uploaded_raw
            uploaded_lcm_df = extract_lcm_channels(backlight_type, uploaded_oc_df)

    lcm_df = uploaded_lcm_df if uploaded_lcm_df is not None else data['lcm'].get(backlight_type)
    has_lcm = lcm_df is not None and not lcm_df.empty

    # LCM 波长数组：上传数据用实际波长，内置数据用 380-780nm
    wl_lcm_override = None
    if uploaded_lcm_df is not None:
        if backlight_type == '整机':
            # 整机模式：从上传的 CSV 中提取波长列
            uploaded_raw2 = parse_uploaded_csv(uploaded_file)
            if uploaded_raw2 is not None and 'wavelength' in uploaded_raw2.columns:
                wl_lcm_override = uploaded_raw2['wavelength'].values.astype(float)
        else:
            # RGB/BGB/BG 模式：LCM 波长与背光波长一致
            wl_lcm_override = spec_df['wavelength'].values.astype(float)

    spec_df = data['spectra'].get(backlight_type)
    if spec_df is None:
        st.error(f'背光类型 "{backlight_type}" 数据缺失')
        st.stop()

    # 原始光谱
    R_raw = np.nan_to_num(spec_df['R'].values.astype(float), nan=0.0)
    G_raw = np.nan_to_num(spec_df['G'].values.astype(float), nan=0.0)
    B_raw = np.nan_to_num(spec_df['B'].values.astype(float), nan=0.0)

    # 波段偏移 — BGB 用 br_shift 控制 R 列, r_intensity 也作用于 R 列
    if is_bgb:
        R_shifted = shift_spectrum(R_raw, wl, br_shift) if br_shift != 0 else R_raw.copy()
        R_opt = R_shifted * r_intensity * br_intensity
    else:
        R_shifted = shift_spectrum(R_raw, wl, r_shift) if r_shift != 0 else R_raw.copy()
        R_opt = R_shifted * r_intensity

    G_shifted = shift_spectrum(G_raw, wl, g_shift) if g_shift != 0 else G_raw.copy()
    B_shifted = shift_spectrum(B_raw, wl, b_shift) if b_shift != 0 else B_raw.copy()

    # 强度调节
    G_opt = G_shifted * g_intensity
    B_opt = B_shifted * b_intensity

    # 变更检测
    if is_bgb:
        _r_shift_eff = br_shift
        _r_int_eff = r_intensity * br_intensity
    else:
        _r_shift_eff = r_shift
        _r_int_eff = r_intensity
    has_change = (_r_shift_eff != 0 or g_shift != 0 or b_shift != 0 or
                  _r_int_eff != 1.0 or g_intensity != 1.0 or b_intensity != 1.0)

else:
    # 无上传文件且非 QD: 使用内置数据
    lcm_df = data['lcm'].get(backlight_type)
    has_lcm = lcm_df is not None and not lcm_df.empty
    wl_lcm_override = None

    spec_df = data['spectra'].get(backlight_type)
    if spec_df is None:
        st.error(f'背光类型 "{backlight_type}" 数据缺失')
        st.stop()

    R_raw = np.nan_to_num(spec_df['R'].values.astype(float), nan=0.0)
    G_raw = np.nan_to_num(spec_df['G'].values.astype(float), nan=0.0)
    B_raw = np.nan_to_num(spec_df['B'].values.astype(float), nan=0.0)

    R_shifted = shift_spectrum(R_raw, wl, r_shift) if r_shift != 0 else R_raw.copy()
    R_opt = R_shifted * r_intensity
    G_shifted = shift_spectrum(G_raw, wl, g_shift) if g_shift != 0 else G_raw.copy()
    B_shifted = shift_spectrum(B_raw, wl, b_shift) if b_shift != 0 else B_raw.copy()
    G_opt = G_shifted * g_intensity
    B_opt = B_shifted * b_intensity

    _r_shift_eff = r_shift
    _r_int_eff = r_intensity
    has_change = (_r_shift_eff != 0 or g_shift != 0 or b_shift != 0 or
                  _r_int_eff != 1.0 or g_intensity != 1.0 or b_intensity != 1.0)

# LCM 频谱色点计算 (精确值，用于色域图和色点表格)
def calc_lcm_coords(lcm_df, r_int, g_int, b_int, r_shift, g_shift, b_shift, cmf_arr, wl_cmf, wl_lcm_override=None):
    """从 LCM 频谱计算 CIE 1931 xy/u'v' 三角形坐标和白点"""
    if lcm_df is None:
        return None, None, None, None
    wl_lcm = wl_lcm_override if wl_lcm_override is not None else np.arange(380, 380 + len(lcm_df), 1).astype(float)
    R_lcm = lcm_df['R_lcm'].values.astype(float)
    G_lcm = lcm_df['G_lcm'].values.astype(float)
    B_lcm = lcm_df['B_lcm'].values.astype(float)
    has_w_lcm = 'W_lcm' in lcm_df.columns

    if r_shift != 0:
        R_lcm = shift_spectrum(R_lcm, wl_lcm, r_shift)
    if g_shift != 0:
        G_lcm = shift_spectrum(G_lcm, wl_lcm, g_shift)
    if b_shift != 0:
        B_lcm = shift_spectrum(B_lcm, wl_lcm, b_shift)

    R_adj = R_lcm * r_int
    G_adj = G_lcm * g_int
    B_adj = B_lcm * b_int

    # 插值到 CMF 波长
    fR = interp1d(wl_lcm, R_adj, bounds_error=False, fill_value=0)
    fG = interp1d(wl_lcm, G_adj, bounds_error=False, fill_value=0)
    fB = interp1d(wl_lcm, B_adj, bounds_error=False, fill_value=0)
    R_cmf = fR(wl_cmf)
    G_cmf = fG(wl_cmf)
    B_cmf = fB(wl_cmf)

    xy_tri = np.array([spectrum_to_xy(R_cmf, cmf_arr), spectrum_to_xy(G_cmf, cmf_arr), spectrum_to_xy(B_cmf, cmf_arr)])
    uv_tri = np.array([spectrum_to_uv(R_cmf, cmf_arr), spectrum_to_uv(G_cmf, cmf_arr), spectrum_to_uv(B_cmf, cmf_arr)])

    # 白点: 若有独立 W_lcm 列 (QD 模式含 QD-R/QD-G), 用它; 否则用 R+G+B
    if has_w_lcm:
        W_lcm = lcm_df['W_lcm'].values.astype(float)
        if r_shift != 0:
            W_lcm = shift_spectrum(W_lcm, wl_lcm, r_shift)
        fW = interp1d(wl_lcm, W_lcm, bounds_error=False, fill_value=0)
        W_cmf = fW(wl_cmf)
    else:
        W_cmf = R_cmf + G_cmf + B_cmf
    W_xy = spectrum_to_xy(W_cmf, cmf_arr)
    W_uv = spectrum_to_uv(W_cmf, cmf_arr)
    return xy_tri, uv_tri, W_xy, W_uv

# 原始 (无调节) 色度坐标 — 基于 LCM 频谱
if has_lcm:
    rgb_tri_xy_before, rgb_tri_uv_before, W_before, W_before_uv = calc_lcm_coords(
        lcm_df, 1.0, 1.0, 1.0, 0, 0, 0, cmf, wl, wl_lcm_override)
    rgb_tri_xy_after, rgb_tri_uv_after, W_after, W_after_uv = calc_lcm_coords(
        lcm_df, _r_int_eff, g_intensity, b_intensity, _r_shift_eff, g_shift, b_shift, cmf, wl, wl_lcm_override)
else:
    rgb_tri_xy_before = np.array([spectrum_to_xy(R_raw, cmf), spectrum_to_xy(G_raw, cmf), spectrum_to_xy(B_raw, cmf)])
    rgb_tri_uv_before = np.array([spectrum_to_uv(R_raw, cmf), spectrum_to_uv(G_raw, cmf), spectrum_to_uv(B_raw, cmf)])
    W_before = spectrum_to_xy(R_raw + G_raw + B_raw, cmf)
    W_before_uv = spectrum_to_uv(R_raw + G_raw + B_raw, cmf)
    rgb_tri_xy_after = np.array([spectrum_to_xy(R_opt, cmf), spectrum_to_xy(G_opt, cmf), spectrum_to_xy(B_opt, cmf)])
    rgb_tri_uv_after = np.array([spectrum_to_uv(R_opt, cmf), spectrum_to_uv(G_opt, cmf), spectrum_to_uv(B_opt, cmf)])
    W_after = spectrum_to_xy(R_opt + G_opt + B_opt, cmf)
    W_after_uv = spectrum_to_uv(R_opt + G_opt + B_opt, cmf)

# CIE 2015 10° 色点 (用于表格)
def calc_lcm_xy10(lcm_df, r_int, g_int, b_int, r_shift, g_shift, b_shift, cmf10_arr, wl10_arr, wl_lcm_override=None):
    """从 LCM 频谱计算 CIE 2015 10° xy"""
    if lcm_df is None or cmf10_arr is None:
        return None, None
    wl_lcm = wl_lcm_override if wl_lcm_override is not None else np.arange(380, 380 + len(lcm_df), 1).astype(float)
    R_lcm = lcm_df['R_lcm'].values.astype(float)
    G_lcm = lcm_df['G_lcm'].values.astype(float)
    B_lcm = lcm_df['B_lcm'].values.astype(float)
    has_w_lcm = 'W_lcm' in lcm_df.columns

    if r_shift != 0:
        R_lcm = shift_spectrum(R_lcm, wl_lcm, r_shift)
    if g_shift != 0:
        G_lcm = shift_spectrum(G_lcm, wl_lcm, g_shift)
    if b_shift != 0:
        B_lcm = shift_spectrum(B_lcm, wl_lcm, b_shift)

    R_adj = R_lcm * r_int
    G_adj = G_lcm * g_int
    B_adj = B_lcm * b_int

    cmf10_full = np.column_stack([wl10_arr, cmf10_arr])
    xy_10 = np.array([
        spectrum_to_xy_10deg(R_adj, wl_lcm, cmf10_full),
        spectrum_to_xy_10deg(G_adj, wl_lcm, cmf10_full),
        spectrum_to_xy_10deg(B_adj, wl_lcm, cmf10_full),
    ])
    if has_w_lcm:
        W_lcm = lcm_df['W_lcm'].values.astype(float)
        if r_shift != 0:
            W_lcm = shift_spectrum(W_lcm, wl_lcm, r_shift)
        W_10 = spectrum_to_xy_10deg(W_lcm, wl_lcm, cmf10_full)
    else:
        W_10 = spectrum_to_xy_10deg(R_adj + G_adj + B_adj, wl_lcm, cmf10_full)
    return xy_10, W_10

lcm_before_10 = calc_lcm_xy10(lcm_df, 1.0, 1.0, 1.0, 0, 0, 0, cmf10, wl10, wl_lcm_override) if has_lcm else (None, None)
lcm_after_10 = calc_lcm_xy10(lcm_df, _r_int_eff, g_intensity, b_intensity, _r_shift_eff, g_shift, b_shift, cmf10, wl10, wl_lcm_override) if has_lcm else (None, None)

# ===================== 主内容 =====================
st.title('RGB/BGB 色域仿真平台')

# 状态栏：根据背光类型显示不同参数
if is_qd:
    # 计算OC穿透率 (W通道平均值)
    qd_oc_df = data['qd_oc']
    if qd_oc_df is not None and 'W' in qd_oc_df.columns:
        oc_transmission = qd_oc_df['W'].mean()
    else:
        oc_transmission = 0.0
    st.caption(f'当前: **QD** 背光 | '
               f'R(KSF)={qd_r_peak}nm/{qd_r_ratio:.2f}x  G(β-Sialon)={qd_g_peak}nm/{qd_g_ratio:.2f}x  B(LED)={qd_b_peak}nm/{qd_b_ratio:.2f}x | '
               f'**OC穿透率={oc_transmission*100:.2f}%**')
elif is_bgb:
    st.caption(f'当前: **{backlight_type}** 背光 | '
               f'R={r_intensity:.2f}x G={g_intensity:.2f}x B_R={br_intensity:.2f}x B={b_intensity:.2f}x | '
               f'G偏移={g_shift:+.1f}nm B_R偏移={br_shift:+.1f}nm B偏移={b_shift:+.1f}nm')
elif is_bg:
    st.caption(f'当前: **{backlight_type}** 背光 | '
               f'R={r_intensity:.2f}x G={g_intensity:.2f}x B={b_intensity:.2f}x | '
               f'G偏移={g_shift:+.1f}nm B偏移={b_shift:+.1f}nm')
elif is_other:
    # 计算OC穿透率 (W通道平均值)
    if oc_ready and 'W' in oc_channels:
        other_oc_transmission = np.mean(oc_channels['W'])
    else:
        other_oc_transmission = 0.0
    st.caption(f'当前: **其他背光** — **OC穿透率={other_oc_transmission*100:.2f}%**')
else:
    st.caption(f'当前: **{backlight_type}** 背光 | '
               f'R={r_intensity:.2f}x G={g_intensity:.2f}x B={b_intensity:.2f}x | '
               f'R偏移={r_shift:+.1f}nm G偏移={g_shift:+.1f}nm B偏移={b_shift:+.1f}nm')

# 用 st.radio 模拟 tabs，通过 session_state 保持当前 tab 选择
_TAB_NAMES = ['光谱分析', '色度图', '色点对比', '色域指标', '详细数据']
if 'active_tab' not in st.session_state:
    st.session_state.active_tab = _TAB_NAMES[0]
active_tab = st.radio('tabs', _TAB_NAMES, index=_TAB_NAMES.index(st.session_state.active_tab),
                       horizontal=True, label_visibility='collapsed', key='active_tab')

# ==================== Tab 1: 光谱分析 ====================
if active_tab == '光谱分析':
    st.subheader('光谱功率分布 (SPD)')

    if has_change:
        fig = go.Figure()
        clrs = {'R': '#FF3333', 'G': '#33CC33', 'B': '#3366FF', 'W': '#888888'}
        W_raw = R_raw + G_raw + B_raw
        W_opt = R_opt + G_opt + B_opt
        for name, raw, opt in [('R', R_raw, R_opt), ('G', G_raw, G_opt), ('B', B_raw, B_opt)]:
            fig.add_trace(go.Scatter(x=wl, y=raw, mode='lines',
                name=f'{name} (原始)', line=dict(width=1.5, color=clrs[name], dash='dot')))
            fig.add_trace(go.Scatter(x=wl, y=opt, mode='lines',
                name=f'{name} (调节后)', line=dict(width=2.5, color=clrs[name])))
        fig.add_trace(go.Scatter(x=wl, y=W_raw, mode='lines',
            name='W (原始)', line=dict(width=1.5, color=clrs['W'], dash='dot')))
        fig.add_trace(go.Scatter(x=wl, y=W_opt, mode='lines',
            name='W (调节后)', line=dict(width=2.5, color=clrs['W'])))
        fig.update_layout(
            title='光谱对比: 原始(虚线) vs 调节后(实线)',
            xaxis_title='波长 (nm)', yaxis_title='相对强度',
            template='plotly_dark', height=450,
            xaxis=dict(range=[380, 780], dtick=20),
            yaxis=dict(rangemode='tozero'),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        W_raw = R_raw + G_raw + B_raw
        st.plotly_chart(plot_spectrum(wl, {'R': R_raw, 'G': G_raw, 'B': B_raw, 'W': W_raw}, '当前光谱'),
                        use_container_width=True)

    if uploaded_oc_df is not None:
        st.markdown('---')
        st.subheader('OC 穿透频谱 (已上传)')
        col_map_oc = {}
        for c in uploaded_oc_df.columns:
            ch = _match_channel(c)
            if ch and ch not in col_map_oc:
                col_map_oc[ch] = c
        oc_spectra = {}
        for ch in ['W', 'R', 'G', 'B']:
            if ch in col_map_oc:
                oc_spectra[ch] = uploaded_oc_df[col_map_oc[ch]].values.astype(float)
        if oc_spectra:
            st.plotly_chart(plot_spectrum(
                uploaded_oc_df['wavelength'].values, oc_spectra,
                '上传 OC 穿透频谱',
            ), use_container_width=True)
    elif backlight_type != '整机' and data['oc'] is not None:
        st.markdown('---')
        st.subheader('OC 穿透频谱 (内置)')
        st.plotly_chart(plot_spectrum(
            data['oc']['wavelength'].values,
            {c: data['oc'][c].values for c in ['W', 'R', 'G', 'B'] if c in data['oc'].columns},
            'OC 穿透频谱',
        ), use_container_width=True)

# ==================== Tab 2: 色度图 ====================
if active_tab == '色度图':
    st.subheader("CIE 1976 u'v' 色度图")

    # 先从 session_state 读取色域图例选项的当前值，用于渲染图表
    show_ntsc = st.session_state.get('show_ntsc', True)
    show_bt709 = st.session_state.get('show_bt709', True)
    show_dci = st.session_state.get('show_dci', True)
    show_adobergb = st.session_state.get('show_adobergb', True)
    show_rec2020 = st.session_state.get('show_rec2020', True)
    show_rgb = st.session_state.get('show_rgb', True)
    show_d65 = st.session_state.get('show_d65', True)
    show_white = st.session_state.get('show_white', True)

    _gamut_checkboxes = {
        'NTSC': show_ntsc, 'BT709': show_bt709, 'DCI-P3': show_dci,
        'Adobe RGB': show_adobergb, 'REC.2020': show_rec2020,
    }
    selected_gamuts = [g for g, v in _gamut_checkboxes.items() if v] or None

    col_before, col_after = st.columns(2)
    with col_before:
        fig_before = plot_cie1976_uv_colourscience(
            tri_before_uv=None, tri_after_uv=rgb_tri_uv_before if show_rgb else None,
            white_before_uv=None, white_after_uv=W_before_uv if show_white else None,
            title="原中心",
            show_gamuts=selected_gamuts, show_rgb=show_rgb,
            show_d65=show_d65, show_white=show_white,
        )
        st.pyplot(fig_before)
    with col_after:
        fig_after = plot_cie1976_uv_colourscience(
            tri_before_uv=None, tri_after_uv=rgb_tri_uv_after if show_rgb else None,
            white_before_uv=None, white_after_uv=W_after_uv if show_white else None,
            title="调节后",
            show_gamuts=selected_gamuts, show_rgb=show_rgb,
            show_d65=show_d65, show_white=show_white,
        )
        st.pyplot(fig_after)

    # ---- 色域图例可勾选（放在色度图下方）----
    st.markdown('**色域图例**')
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        show_ntsc = st.checkbox('NTSC', value=show_ntsc, key='show_ntsc')
        show_bt709 = st.checkbox('BT709 / sRGB', value=show_bt709, key='show_bt709')
    with c2:
        show_dci = st.checkbox('DCI-P3', value=show_dci, key='show_dci')
        show_adobergb = st.checkbox('Adobe RGB', value=show_adobergb, key='show_adobergb')
    with c3:
        show_rec2020 = st.checkbox('BT.2020', value=show_rec2020, key='show_rec2020')
        show_rgb = st.checkbox('实测 RGB', value=show_rgb, key='show_rgb')
    with c4:
        show_d65 = st.checkbox('D65 白点', value=show_d65, key='show_d65')
        show_white = st.checkbox('白点 W', value=show_white, key='show_white')

    # 色度坐标表
    d65_uv = xy_to_uv_arr(D65_XY.reshape(1, 2))[0]
    st.dataframe(pd.DataFrame({
        '通道': ['R', 'G', 'B', 'W (白点)', 'D65 (参考)'],
        'x': [rgb_tri_xy_after[0,0], rgb_tri_xy_after[1,0], rgb_tri_xy_after[2,0], W_after[0], D65_XY[0]],
        'y': [rgb_tri_xy_after[0,1], rgb_tri_xy_after[1,1], rgb_tri_xy_after[2,1], W_after[1], D65_XY[1]],
        "u'": [rgb_tri_uv_after[0,0], rgb_tri_uv_after[1,0], rgb_tri_uv_after[2,0], W_after_uv[0], d65_uv[0]],
        "v'": [rgb_tri_uv_after[0,1], rgb_tri_uv_after[1,1], rgb_tri_uv_after[2,1], W_after_uv[1], d65_uv[1]],
    }).style.format({'x':'{:.4f}','y':'{:.4f}',"u'":'{:.4f}',"v'":'{:.4f}'}),
        use_container_width=True, hide_index=True)

    st.markdown(
        f'**白点偏差:** Δxy = {np.linalg.norm(W_after - D65_XY):.4f} | '
        f"Δu'v' = {np.linalg.norm(W_after_uv - d65_uv):.4f}"
    )

# ==================== Tab 3: 色点对比 ====================
if active_tab == '色点对比':
    st.subheader('中心色坐标对比')

    # 行颜色配置
    row_colors = {
        'W': {'bg': '#444444', 'text': '#FFFFFF'},
        'R': {'bg': '#661111', 'text': '#FF6666'},
        'G': {'bg': '#116611', 'text': '#66FF66'},
        'B': {'bg': '#111166', 'text': '#6666FF'},
        'BK': {'bg': '#222222', 'text': '#888888'},
    }

    def make_styled_table(data_rows, title):
        """生成带颜色标记的色点表格 HTML"""
        html = f'<div style="margin-bottom:10px"><b>{title}</b></div>'
        html += '<table style="border-collapse:collapse;width:100%;font-family:monospace;font-size:14px">'
        html += '<tr style="background:#333;color:#fff">'
        html += '<th style="padding:6px 12px;border:1px solid #555;text-align:center">通道</th>'
        html += '<th style="padding:6px 12px;border:1px solid #555;text-align:center" colspan="2">CIE 1931 xy</th>'
        html += '<th style="padding:6px 12px;border:1px solid #555;text-align:center" colspan="2">CIE 2015 10° xy</th>'
        html += '</tr>'
        html += '<tr style="background:#2a2a2a;color:#aaa;font-size:12px">'
        html += '<th style="padding:4px 12px;border:1px solid #555"></th>'
        html += '<th style="padding:4px 12px;border:1px solid #555;text-align:center">x</th>'
        html += '<th style="padding:4px 12px;border:1px solid #555;text-align:center">y</th>'
        html += '<th style="padding:4px 12px;border:1px solid #555;text-align:center">x</th>'
        html += '<th style="padding:4px 12px;border:1px solid #555;text-align:center">y</th>'
        html += '</tr>'
        for ch, x1931, y1931, x10, y10 in data_rows:
            rc = row_colors.get(ch, {'bg': '#333', 'text': '#ccc'})
            html += f'<tr style="background:{rc["bg"]};color:{rc["text"]}">'
            html += f'<td style="padding:6px 12px;border:1px solid #555;font-weight:bold;text-align:center">{ch}</td>'
            html += f'<td style="padding:6px 12px;border:1px solid #555;text-align:center">{x1931:.4f}</td>'
            html += f'<td style="padding:6px 12px;border:1px solid #555;text-align:center">{y1931:.4f}</td>'
            html += f'<td style="padding:6px 12px;border:1px solid #555;text-align:center">{x10:.4f}</td>'
            html += f'<td style="padding:6px 12px;border:1px solid #555;text-align:center">{y10:.4f}</td>'
            html += '</tr>'
        html += '</table>'
        return html

    if has_lcm:
        # CIE 2015 10° xy — 调节前
        xy10_before, W10_before = lcm_before_10
        rows_before = []
        if W_before is not None and W10_before is not None:
            rows_before.append(('W', W_before[0], W_before[1], W10_before[0], W10_before[1]))
        for i, ch in enumerate(['R', 'G', 'B']):
            rows_before.append((ch, rgb_tri_xy_before[i, 0], rgb_tri_xy_before[i, 1],
                                xy10_before[i, 0], xy10_before[i, 1]))
        rows_before.append(('BK', 0.0, 0.0, 0.0, 0.0))

        # CIE 2015 10° xy — 调节后
        xy10_after, W10_after = lcm_after_10
        rows_after = []
        if W_after is not None and W10_after is not None:
            rows_after.append(('W', W_after[0], W_after[1], W10_after[0], W10_after[1]))
        for i, ch in enumerate(['R', 'G', 'B']):
            rows_after.append((ch, rgb_tri_xy_after[i, 0], rgb_tri_xy_after[i, 1],
                                xy10_after[i, 0], xy10_after[i, 1]))
        rows_after.append(('BK', 0.0, 0.0, 0.0, 0.0))

        col_before, col_after = st.columns(2)
        with col_before:
            st.markdown(make_styled_table(rows_before, '调节前 (原中心)'), unsafe_allow_html=True)
        with col_after:
            st.markdown(make_styled_table(rows_after, '调节后'), unsafe_allow_html=True)
    else:
        st.warning('LCM 频谱数据缺失，使用光谱近似值')
        rows_after = [('W', W_after[0], W_after[1], W_after[0], W_after[1])]
        for i, ch in enumerate(['R', 'G', 'B']):
            rows_after.append((ch, rgb_tri_xy_after[i, 0], rgb_tri_xy_after[i, 1],
                                rgb_tri_xy_after[i, 0], rgb_tri_xy_after[i, 1]))
        rows_after.append(('BK', 0.0, 0.0, 0.0, 0.0))
        st.markdown(make_styled_table(rows_after, '中心色坐标'), unsafe_allow_html=True)

# ==================== Tab 4: 色域指标 ====================
if active_tab == '色域指标':
    st.subheader('色域覆盖率分析')

    # 计算前后两组数据
    results_before = calc_all_gamuts(rgb_tri_xy_before, rgb_tri_uv_before)
    results_after = calc_all_gamuts(rgb_tri_xy_after, rgb_tri_uv_after)

    def _val_color(val):
        """根据数值返回背景色和文字色"""
        if val >= 1.0:
            return '#1a5c2a', 'white'   # 深绿 — 超过100%
        elif val >= 0.9:
            return '#2e7d32', 'white'   # 绿 — 90%+
        elif val >= 0.7:
            return '#1565c0', 'white'   # 蓝 — 70%+
        else:
            return '#4a4a4a', '#ccc'    # 灰 — 低

    def _pct_color(pct):
        """根据百分比返回 Excel 风格的连续色阶背景色和文字颜色
        色阶: 深青蓝(高) → 浅青(中) → 白(低)
        """
        # clamp to [80, 180] range
        t = max(0.0, min(1.0, (pct - 80) / 100))
        # RGB interpolation: white(255,255,255) → dark teal(26,100,118)
        r = int(255 + (26 - 255) * t)
        g = int(255 + (100 - 255) * t)
        b = int(255 + (118 - 255) * t)
        bg = f'#{r:02x}{g:02x}{b:02x}'
        fg = 'white' if t > 0.55 else '#333'
        return bg, fg

    def make_gamut_table(results, title):
        """生成 Excel 风格的色域指标表格"""
        gamut_order = ['NTSC', 'BT709', 'DCI-P3', 'Adobe RGB', 'REC.2020']
        gamut_display = {
            'NTSC': 'NTSC', 'BT709': 'BT709\nsRGB', 'DCI-P3': 'DCI-P3',
            'Adobe RGB': 'Adobe\nRGB', 'REC.2020': 'REC.2020',
        }

        def cell_html(val, pct):
            bg, fg = _pct_color(pct)
            return f'<td style="padding:5px 8px;border:1px solid #999;text-align:center;background:{bg};color:{fg};font-weight:bold">{val}</td>'

        html = f'<div style="margin-bottom:6px;font-weight:bold;font-size:14px">{title}</div>'
        html += '<table style="border-collapse:collapse;width:100%;font-family:Arial,sans-serif;font-size:12px">'
        # 表头
        html += '<tr style="background:#4472c4;color:white">'
        html += '<th style="padding:6px;border:1px solid #999;text-align:center">色域(Color Gamut)</th>'
        html += '<th style="padding:6px;border:1px solid #999;text-align:center">指标</th>'
        html += '<th style="padding:6px;border:1px solid #999;text-align:center">CIE1931 xy</th>'
        html += '<th style="padding:6px;border:1px solid #999;text-align:center">CIE1976 u\'v\'</th>'
        html += '</tr>'

        for gname in gamut_order:
            r = results[gname]
            metrics = [
                ('覆盖率(Area)', r['coverage_xy']*100, r['coverage_uv']*100),
                ('重合度', r['overlap_xy']*100, r['overlap_uv']*100),
                ('三角形重合度', r['tor_xy']*100, r['tor_uv']*100),
            ]
            for mi, (mname, v_xy, v_uv) in enumerate(metrics):
                html += '<tr>'
                if mi == 0:
                    html += f'<td style="padding:6px;border:1px solid #999;text-align:center;font-weight:bold;background:#e8e8e8;vertical-align:middle" rowspan="3">{gamut_display[gname]}</td>'
                html += f'<td style="padding:5px 8px;border:1px solid #999;text-align:center;background:#f0f0f0">{mname}</td>'
                html += cell_html(f'{v_xy:.2f}%', v_xy)
                html += cell_html(f'{v_uv:.2f}%', v_uv)
                html += '</tr>'

        html += '</table>'
        return html

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(make_gamut_table(results_before, '原始'), unsafe_allow_html=True)
    with col2:
        st.markdown(make_gamut_table(results_after, '调整后'), unsafe_allow_html=True)

# ==================== Tab 5: 详细数据 ====================
if active_tab == '详细数据':
    st.subheader('光谱数据')

    show_range = st.slider('波长范围', 380, 780, (380, 780), step=5)
    mask = (wl >= show_range[0]) & (wl <= show_range[1])

    detail_df = pd.DataFrame({'波长(nm)': wl[mask].astype(int)})
    if has_change:
        detail_df['R(原始)'] = R_raw[mask]
        detail_df['G(原始)'] = G_raw[mask]
        detail_df['B(原始)'] = B_raw[mask]
    detail_df['R'] = R_opt[mask]
    detail_df['G'] = G_opt[mask]
    detail_df['B'] = B_opt[mask]

    st.dataframe(detail_df.style.format('{:.6f}'), use_container_width=True, hide_index=True)
    st.download_button('下载 CSV', detail_df.to_csv(index=False).encode('utf-8-sig'),
                       f'spectrum_{backlight_type}.csv', 'text/csv')

# ===================== 页脚 =====================
st.markdown('---')
st.caption('RGB/BGB 色域仿真平台 v2.1 | 基于 CIE 1931 / CIE 1976 色度系统')
