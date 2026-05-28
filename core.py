# -*- coding: utf-8 -*-
"""色域仿真核心计算模块"""
import numpy as np
from shapely.geometry import Polygon

# ===================== 标准色域定义 =====================
# CIE 1931 xy 坐标
GAMUTS_XY = {
    'NTSC':     np.array([[0.670, 0.330], [0.210, 0.710], [0.140, 0.080]]),
    'BT709':    np.array([[0.640, 0.330], [0.300, 0.600], [0.150, 0.060]]),
    'DCI-P3':   np.array([[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]]),
    'Adobe RGB': np.array([[0.640, 0.330], [0.210, 0.710], [0.150, 0.060]]),
    'REC.2020': np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]),
}

# CIE 1976 u'v' 坐标 (由 xy 转换)
def xy_to_uv_arr(xy_arr):
    """将 Nx2 的 xy 坐标数组转换为 u'v'"""
    uvp = []
    for x, y in xy_arr:
        d = -2*x + 12*y + 3
        u = 4*x / d
        v = 9*y / d
        uvp.append([u, v])
    return np.array(uvp)

GAMUTS_UV = {k: xy_to_uv_arr(v) for k, v in GAMUTS_XY.items()}

# D65 白点
D65_XY = np.array([0.3127, 0.3290])

# ===================== 色空间转换 =====================
def spectrum_to_xyz(spectrum, cmf):
    """光谱 → CIE XYZ (380-780nm, 1nm step)"""
    return np.array([
        np.dot(spectrum, cmf[:, 0]),
        np.dot(spectrum, cmf[:, 1]),
        np.dot(spectrum, cmf[:, 2]),
    ])

def xyz_to_xy(xyz):
    """XYZ → CIE 1931 xy"""
    s = xyz[0] + xyz[1] + xyz[2]
    if s < 1e-12:
        return np.array([0.0, 0.0])
    return np.array([xyz[0] / s, xyz[1] / s])

def xyz_to_uv(xyz):
    """XYZ → CIE 1976 u'v'"""
    X, Y, Z = xyz
    d = X + 15*Y + 3*Z
    if d < 1e-12 or not np.isfinite(d):
        return np.array([0.0, 0.0])
    return np.array([4*X / d, 9*Y / d])

def spectrum_to_xy(spectrum, cmf):
    return xyz_to_xy(spectrum_to_xyz(spectrum, cmf))

def spectrum_to_uv(spectrum, cmf):
    return xyz_to_uv(spectrum_to_xyz(spectrum, cmf))

# ===================== 色域计算 =====================
def _sort_triangle(pts):
    """按角度排序三角形顶点"""
    c = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(angles)]

def _safe_polygon(pts):
    try:
        pts = _sort_triangle(pts)
        if not np.all(np.isfinite(pts)):
            return None
        poly = Polygon(pts)
        return poly if poly.area > 1e-10 else None
    except Exception:
        return None

def _max_triangle_area(pts):
    """从点集中找到面积最大的三角形 (VBA MaxTriangleArea 移植)"""
    n = len(pts)
    if n < 3:
        return 0.0
    max_area = 0.0
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            for k in range(j + 1, n):
                area = 0.5 * abs(
                    pts[i][0] * (pts[j][1] - pts[k][1]) +
                    pts[j][0] * (pts[k][1] - pts[i][1]) +
                    pts[k][0] * (pts[i][1] - pts[j][1]))
                if area > max_area:
                    max_area = area
    return max_area

def calc_gamut_metrics(src_tri, target_tri):
    """计算色域覆盖率、重合度、三角形重合度(TOR)
    src_tri, target_tri: 3x2 numpy array
    返回 (coverage, overlap, tor)
    """
    p1 = _safe_polygon(src_tri)
    p2 = _safe_polygon(target_tri)
    if p1 is None or p2 is None:
        return 0.0, 0.0, 0.0
    inter = p1.intersection(p2)
    inter_area = inter.area
    area_s = p1.area
    area_t = p2.area
    if area_t < 1e-12:
        return 0.0, 0.0, 0.0
    coverage = area_s / area_t
    overlap = inter_area / area_t
    # TOR: max triangle from intersection polygon vertices (Excel MaxTriangleArea)
    inter_pts = np.array(inter.exterior.coords) if inter.geom_type == 'Polygon' else []
    if len(inter_pts) >= 3:
        tor_area = _max_triangle_area(inter_pts)
    else:
        tor_area = inter_area
    tor = tor_area / area_t
    return coverage, overlap, tor

def calc_all_gamuts(rgb_tri_xy, rgb_tri_uv):
    """计算 RGB 色域对所有标准的指标
    返回 dict: {gamut_name: {coverage_xy, overlap_xy, tor_xy, coverage_uv, overlap_uv, tor_uv}}
    """
    results = {}
    for name in GAMUTS_XY:
        c_xy, o_xy, t_xy = calc_gamut_metrics(rgb_tri_xy, GAMUTS_XY[name])
        c_uv, o_uv, t_uv = calc_gamut_metrics(rgb_tri_uv, GAMUTS_UV[name])
        results[name] = {
            'coverage_xy': c_xy, 'overlap_xy': o_xy, 'tor_xy': t_xy,
            'coverage_uv': c_uv, 'overlap_uv': o_uv, 'tor_uv': t_uv,
        }
    return results

# ===================== CIE 2015 10° CMF =====================
def load_cie2015_10deg_cmf(data_dir):
    """加载 CIE 2015 10° 标准观察者颜色匹配函数"""
    import os, pandas as pd
    path = os.path.join(data_dir, 'cie2015_10deg_cmf.csv')
    df = pd.read_csv(path)
    return df[['wavelength', 'x_bar', 'y_bar', 'z_bar']].values

def spectrum_to_xy_10deg(spectrum, wl_spec, cmf10):
    """用 CIE 2015 10° CMF 计算光谱的 xy 色度坐标"""
    from scipy.interpolate import interp1d
    wl_cmf = cmf10[:, 0]
    f = interp1d(wl_spec, spectrum, bounds_error=False, fill_value=0)
    spec_interp = f(wl_cmf)
    X = np.dot(spec_interp, cmf10[:, 1])
    Y = np.dot(spec_interp, cmf10[:, 2])
    Z = np.dot(spec_interp, cmf10[:, 3])
    s = X + Y + Z
    if s < 1e-12:
        return np.array([0.0, 0.0])
    return np.array([X / s, Y / s])

# ===================== 光谱操作 =====================
def shift_spectrum(spectrum, wl, shift_nm):
    """光谱平移 (nm)"""
    from scipy.interpolate import interp1d
    f = interp1d(wl, spectrum, kind='cubic', bounds_error=False, fill_value=0)
    return f(wl - shift_nm)

def normalize_spectrum(spectrum):
    """归一化光谱到 [0, 1]"""
    mx = np.max(np.abs(spectrum))
    return spectrum / mx if mx > 1e-12 else spectrum

# ===================== OC 频谱仿真 =====================
BACKLIGHT_TYPES = ['YAG', 'Nitride', 'KSF', 'QD']
BACKLIGHT_NAMES = {
    'YAG': 'YAG',
    'Nitride': '氮化物',
    'KSF': 'KSF+β-Sialon+535',
    'QD': '正常QD',
    'ExcelNative': 'Excel Native',
}

def load_blu_spectra(data_dir):
    """加载背光 BLU 光谱 (380-780nm, 1nm step)"""
    import os, pandas as pd
    path = os.path.join(data_dir, 'blu_spectra.csv')
    df = pd.read_csv(path)
    result = {
        'YAG': df['YAG'].values,
        'Nitride': df['Nitride'].values,
        'KSF': df['KSF'].values,
        'QD': df['QD'].values,
    }
    if 'B_LED' in df.columns:
        result['B_LED'] = df['B_LED'].values
    if 'BetaSialon' in df.columns:
        result['BetaSialon'] = df['BetaSialon'].values
    return df['wavelength'].values, result

def analyze_oc_spectrum(oc_wl, oc_channels, cmf, blu_data):
    """分析 OC 穿透频谱，计算 4 种背光类型的色点和色域指标

    参数:
        oc_wl: OC 波长数组 (nm)
        oc_channels: dict {'W': array, 'R': array, 'G': array, 'B': array}
        cmf: CIE 1931 2° CMF (Nx3 array: x_bar, y_bar, z_bar)
        blu_data: dict {'YAG': array, 'Nitride': array, 'KSF': array, 'QD': array}

    返回:
        dict[背光类型] = {
            'xy': {'W': (x,y), 'R': (x,y), 'G': (x,y), 'B': (x,y)},
            'uv': {'W': (u,v), 'R': (u,v), 'G': (u,v), 'B': (u,v)},
            'gamuts': {标准名: {coverage_xy, overlap_xy, tor_xy, coverage_uv, overlap_uv, tor_uv}}
        }
    """
    from scipy.interpolate import interp1d

    # 对齐波长到 CMF 波长范围
    cmf_wl = cmf[:, 0] if cmf.shape[1] > 3 else np.arange(380, 781)
    if cmf.shape[1] > 3:
        cmf_xy = cmf[:, 1:4]  # x_bar, y_bar, z_bar
    else:
        cmf_xy = cmf

    results = {}
    for blu_name in BACKLIGHT_TYPES:
        blu_spec = blu_data[blu_name]

        # 计算 LCM = BLU × OC，然后积分得到 XYZ
        color_xy = {}
        color_uv = {}
        gamuts_xy = {}
        gamuts_uv = {}

        for ch_name, oc_spec in oc_channels.items():
            lcm = blu_spec * oc_spec
            # 插值到 CMF 波长 (如果需要)
            if len(lcm) == len(cmf_wl):
                lcm_interp = lcm
            else:
                f_interp = interp1d(oc_wl, lcm, bounds_error=False, fill_value=0)
                lcm_interp = f_interp(cmf_wl)

            X = np.dot(lcm_interp, cmf_xy[:, 0])
            Y = np.dot(lcm_interp, cmf_xy[:, 1])
            Z = np.dot(lcm_interp, cmf_xy[:, 2])
            s = X + Y + Z
            if s > 1e-12:
                x = X / s
                y = Y / s
            else:
                x, y = 0.0, 0.0
            color_xy[ch_name] = (x, y)

            # u'v'
            d = X + 15 * Y + 3 * Z
            if d > 1e-12:
                u = 4 * X / d
                v = 9 * Y / d
            else:
                u, v = 0.0, 0.0
            color_uv[ch_name] = (u, v)

        # 计算色域三角形 (用 R, G, B 色点)
        rgb_tri_xy = np.array([color_xy['R'], color_xy['G'], color_xy['B']])
        rgb_tri_uv = np.array([color_uv['R'], color_uv['G'], color_uv['B']])

        gamut_results = calc_all_gamuts(rgb_tri_xy, rgb_tri_uv)

        results[blu_name] = {
            'xy': color_xy,
            'uv': color_uv,
            'gamuts': gamut_results,
        }

    return results


# ===================== 手动输入模式 =====================
def generate_gaussian_spectrum(wl, peak_nm, fwhm_nm):
    """生成高斯光谱: peak_nm 峰值波长, fwhm_nm 半高全宽"""
    sigma = fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-0.5 * ((wl - peak_nm) / sigma) ** 2)


# ===================== FWHM 计算 (移植自 VBA Sheet2/Sheet11) =====================
def calc_fwhm(spectrum, threshold_ratio=0.5):
    """计算光谱的半高全宽 (FWHM)
    
    移植自 VBA 宏: 从峰值位置向两侧扫描, 找到强度低于 peak * threshold_ratio 的位置
    
    参数:
        spectrum: 1D numpy array, 光谱强度数据
        threshold_ratio: 阈值比例, 默认 0.5 (即峰值的50%)
    
    返回:
        dict: {
            'peak_idx': 峰值索引,
            'peak_val': 峰值强度,
            'fwhm': 半高全宽 (索引数, 对于1nm步长即为nm),
            'left_hw': 左半宽,
            'right_hw': 右半宽,
            'threshold': 阈值强度
        }
    """
    if spectrum is None or len(spectrum) < 3:
        return {'peak_idx': 0, 'peak_val': 0, 'fwhm': 0, 'left_hw': 0, 'right_hw': 0, 'threshold': 0}
    
    spec = np.asarray(spectrum, dtype=float)
    peak_idx = int(np.argmax(spec))
    peak_val = spec[peak_idx]
    
    if peak_val <= 0:
        return {'peak_idx': peak_idx, 'peak_val': 0, 'fwhm': 0, 'left_hw': 0, 'right_hw': 0, 'threshold': 0}
    
    threshold = peak_val * threshold_ratio
    n = len(spec)
    
    # 向左扫描 (VBA: For j = 9 To 50, If .Cells(k - j, col).Value < threshold)
    left_hw = 0
    for j in range(1, min(51, peak_idx + 1)):
        if spec[peak_idx - j] < threshold:
            left_hw = j - 1
            break
    else:
        left_hw = min(50, peak_idx)
    
    # 向右扫描
    right_hw = 0
    for j in range(1, min(51, n - peak_idx)):
        if spec[peak_idx + j] < threshold:
            right_hw = j - 1
            break
    else:
        right_hw = min(51, n - peak_idx - 1)
    
    fwhm = left_hw + right_hw
    
    return {
        'peak_idx': peak_idx,
        'peak_val': float(peak_val),
        'fwhm': int(fwhm),
        'left_hw': int(left_hw),
        'right_hw': int(right_hw),
        'threshold': float(threshold),
    }


# ===================== 荧光粉类型定义 (移植自 VBA Sheet8) =====================
# 对应 Sheet3 的列索引 (VBA 中的 R_Addres)
PHOSPHOR_TYPES = {
    'KSF':      {'old_peak': 631, 'col': 15, 'desc': 'KSF (氟硅酸钾)'},
    'KTF':      {'old_peak': 631, 'col': 16, 'desc': 'KTF'},
    'KGF':      {'old_peak': 631, 'col': 17, 'desc': 'KGF'},
    'HR-777':   {'old_peak': 631, 'col': 18, 'desc': 'HR-777'},
    '680F':     {'old_peak': 680, 'col': 19, 'desc': '680F'},
    'FR690':    {'old_peak': 690, 'col': 20, 'desc': 'FR690'},
    'FR713':    {'old_peak': 713, 'col': 21, 'desc': 'FR713'},
    'RGB MINI-R': {'old_peak': 634, 'col': 36, 'desc': 'RGB MINI-R'},
}

# RGB-MINI WRGB 混合矩阵默认系数
# 对应 Sheet8 cells(9-12, 10-12)
DEFAULT_WRGB_MATRIX = {
    'W': [1.0, 1.0, 1.0],   # W_Mix_R, W_Mix_G, W_Mix_B
    'R': [1.0, 0.0, 0.0],   # R_Mix_R, R_Mix_G, R_Mix_B
    'G': [0.0, 1.0, 0.0],   # G_Mix_R, G_Mix_G, G_Mix_B
    'B': [0.0, 0.0, 1.0],   # B_Mix_R, B_Mix_G, B_Mix_B
}


# ===================== 背光类型光谱选择 (移植自 VBA Sheet11) =====================
BACKLIGHT_SPECTRUM_MAP = {
    'YAG':       2,   # Sheet3 列2
    'KSF+G535':  4,   # Sheet3 列4
    'KSF+G540':  39,  # Sheet3 列39
    'QD':        5,   # Sheet3 列5
    'RGBLED':    35,  # Sheet3 列35
}
