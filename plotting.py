# -*- coding: utf-8 -*-
"""Plotly 交互式图表模块"""
import numpy as np
import plotly.graph_objects as go
from core import GAMUTS_XY, GAMUTS_UV, D65_XY, xy_to_uv_arr

# ===================== CIE 舌形轨迹数据 =====================
_CIE1931_TONGUE_XY = np.array([
    [0.1741, 0.0050], [0.1740, 0.0050], [0.1738, 0.0049], [0.1736, 0.0049],
    [0.1733, 0.0048], [0.1730, 0.0048], [0.1726, 0.0048], [0.1721, 0.0048],
    [0.1714, 0.0048], [0.1703, 0.0048], [0.1689, 0.0048], [0.1669, 0.0048],
    [0.1644, 0.0051], [0.1611, 0.0058], [0.1566, 0.0100], [0.1510, 0.0200],
    [0.1440, 0.0390], [0.1355, 0.0600], [0.1241, 0.0910], [0.1096, 0.1320],
    [0.0913, 0.1850], [0.0687, 0.2530], [0.0454, 0.3280], [0.0235, 0.4000],
    [0.0087, 0.4600], [0.0039, 0.5180], [0.0139, 0.5840], [0.0389, 0.6440],
    [0.0743, 0.6950], [0.1142, 0.7350], [0.1547, 0.7620], [0.1929, 0.7750],
    [0.2296, 0.7760], [0.2658, 0.7670], [0.3016, 0.7510], [0.3373, 0.7290],
    [0.3731, 0.7030], [0.4087, 0.6740], [0.4441, 0.6420], [0.4788, 0.6080],
    [0.5125, 0.5730], [0.5448, 0.5370], [0.5752, 0.5000], [0.6029, 0.4620],
    [0.6270, 0.4260], [0.6482, 0.3910], [0.6658, 0.3590], [0.6801, 0.3300],
    [0.6915, 0.3020], [0.7006, 0.2770], [0.7079, 0.2540], [0.7140, 0.2320],
    [0.7190, 0.2120], [0.7230, 0.1930], [0.7260, 0.1760], [0.7283, 0.1600],
    [0.7300, 0.1450], [0.7311, 0.1320], [0.7320, 0.1200], [0.7327, 0.1090],
    [0.7334, 0.0990], [0.7340, 0.0900], [0.7344, 0.0810], [0.7346, 0.0730],
    [0.7347, 0.0650], [0.7347, 0.0580], [0.7347, 0.0520], [0.7347, 0.0460],
    [0.7347, 0.0410], [0.7347, 0.0360], [0.7347, 0.0320], [0.7347, 0.0280],
])

_WAVELENGTH_LABELS_XY = [
    ([0.1741, 0.0050], '380'), ([0.1440, 0.0390], '420'), ([0.0913, 0.1850], '460'),
    ([0.0454, 0.3280], '490'), ([0.0235, 0.4000], '510'), ([0.0087, 0.4600], '520'),
    ([0.0139, 0.5840], '540'), ([0.0743, 0.6950], '560'), ([0.1547, 0.7620], '580'),
    ([0.2658, 0.7670], '600'), ([0.4441, 0.6420], '620'), ([0.6270, 0.4260], '650'),
    ([0.7347, 0.2800], '700'),
]

_CIE1976_TONGUE_UV = xy_to_uv_arr(_CIE1931_TONGUE_XY)
_WAVELENGTH_LABELS_UV = [(xy_to_uv_arr(np.array([p]))[0], lbl) for p, lbl in _WAVELENGTH_LABELS_XY]

GAMUT_COLORS = {
    'NTSC':      '#FF6600',
    'BT709':     '#00CCCC',
    'DCI-P3':    '#CC00CC',
    'Adobe RGB': '#CCCC00',
    'REC.2020':  '#888888',
}

_DARK_LAYOUT = dict(
    template='plotly_dark',
    paper_bgcolor='#1a1a2e',
    plot_bgcolor='#1a1a2e',
)


# ===================== 光谱图 =====================
def plot_spectrum(wl, spectra_dict, title='光谱功率分布'):
    fig = go.Figure()
    color_map = {'R': '#FF3333', 'G': '#33CC33', 'B': '#3366FF',
                 'W': '#888888', 'BK': '#333333'}
    for name, spec in spectra_dict.items():
        fig.add_trace(go.Scatter(
            x=wl, y=spec, mode='lines', name=name,
            line=dict(width=2, color=color_map.get(name, None)),
        ))
    fig.update_layout(
        title=title, xaxis_title='波长 (nm)', yaxis_title='相对强度',
        **_DARK_LAYOUT, height=400,
        xaxis=dict(range=[380, 780], dtick=20, gridcolor='#333'),
        yaxis=dict(rangemode='tozero', gridcolor='#333'),
    )
    return fig


# ===================== 色度图 (所有色域在一张图) =====================
def plot_chromaticity_uv_combined(tri_uv=None, white_uv=None):
    """CIE 1976 u'v' — 所有色域标准在同一张图上"""
    fig = go.Figure()

    # 舌形轨迹
    fig.add_trace(go.Scatter(
        x=_CIE1976_TONGUE_UV[:, 0], y=_CIE1976_TONGUE_UV[:, 1],
        mode='lines', name='舌形轨迹',
        line=dict(color='white', width=1.5), showlegend=False,
    ))
    for pt, lbl in _WAVELENGTH_LABELS_UV:
        fig.add_annotation(x=pt[0], y=pt[1], text=lbl, showarrow=False,
                           font=dict(size=9, color='#AAAAAA'))

    # 所有标准色域 (虚线)
    for gname, pts_uv in GAMUTS_UV.items():
        closed = np.vstack([pts_uv, pts_uv[0]])
        fig.add_trace(go.Scatter(
            x=closed[:, 0], y=closed[:, 1], mode='lines', name=gname,
            line=dict(color=GAMUT_COLORS[gname], width=1.5, dash='dash'),
        ))

    # 实测 RGB 三角形 (白色实线)
    if tri_uv is not None:
        closed = np.vstack([tri_uv, tri_uv[0]])
        fig.add_trace(go.Scatter(
            x=closed[:, 0], y=closed[:, 1],
            mode='lines+markers', name='实测 RGB',
            line=dict(color='white', width=2.5),
            marker=dict(size=10, color=['#FF0000', '#00FF00', '#0066FF', '#FF0000'],
                        line=dict(color='white', width=1)),
        ))
        for i, lbl in enumerate(['R', 'G', 'B']):
            fig.add_annotation(
                x=tri_uv[i, 0], y=tri_uv[i, 1], text=f' <b>{lbl}</b>',
                showarrow=True, arrowhead=0, arrowcolor='white',
                ax=25 if i != 1 else 0, ay=-25 if i != 1 else -30,
                font=dict(size=14, color='white'),
            )

    # 白点
    if white_uv is not None:
        fig.add_trace(go.Scatter(
            x=[white_uv[0]], y=[white_uv[1]], mode='markers+text', name='白点 W',
            marker=dict(size=10, color='white', symbol='cross-thin',
                        line=dict(color='white', width=2)),
            text=['W'], textposition='top right',
            textfont=dict(size=12, color='white'),
        ))

    # D65
    d65_uv = xy_to_uv_arr(D65_XY.reshape(1, 2))[0]
    fig.add_trace(go.Scatter(
        x=[d65_uv[0]], y=[d65_uv[1]], mode='markers+text', name='D65',
        marker=dict(size=8, color='#FFD700', symbol='diamond',
                    line=dict(color='white', width=1)),
        text=['D65'], textposition='top left',
        textfont=dict(size=11, color='#FFD700'),
    ))

    fig.update_layout(
        title=dict(text="CIE 1976 u'v' — 所有色域标准", font=dict(size=16)),
        **_DARK_LAYOUT, height=620, width=720,
        xaxis=dict(title="u'", range=[-0.02, 0.65], gridcolor='#444',
                   scaleanchor='y', scaleratio=1),
        yaxis=dict(title="v'", range=[-0.02, 0.62], gridcolor='#444'),
        legend=dict(x=1.02, y=1, font=dict(size=11)),
        margin=dict(l=60, r=160, t=60, b=60),
    )
    return fig


def plot_chromaticity_xy_combined(tri_xy=None, white_xy=None):
    """CIE 1931 xy — 所有色域标准在同一张图上"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=_CIE1931_TONGUE_XY[:, 0], y=_CIE1931_TONGUE_XY[:, 1],
        mode='lines', name='舌形轨迹',
        line=dict(color='white', width=1.5), showlegend=False,
    ))
    for pt, lbl in _WAVELENGTH_LABELS_XY:
        fig.add_annotation(x=pt[0], y=pt[1], text=lbl, showarrow=False,
                           font=dict(size=9, color='#AAAAAA'))

    for gname, pts in GAMUTS_XY.items():
        closed = np.vstack([pts, pts[0]])
        fig.add_trace(go.Scatter(
            x=closed[:, 0], y=closed[:, 1], mode='lines', name=gname,
            line=dict(color=GAMUT_COLORS[gname], width=1.5, dash='dash'),
        ))

    if tri_xy is not None:
        closed = np.vstack([tri_xy, tri_xy[0]])
        fig.add_trace(go.Scatter(
            x=closed[:, 0], y=closed[:, 1],
            mode='lines+markers', name='实测 RGB',
            line=dict(color='white', width=2.5),
            marker=dict(size=10, color=['#FF0000', '#00FF00', '#0066FF', '#FF0000'],
                        line=dict(color='white', width=1)),
        ))
        for i, lbl in enumerate(['R', 'G', 'B']):
            fig.add_annotation(
                x=tri_xy[i, 0], y=tri_xy[i, 1], text=f' <b>{lbl}</b>',
                showarrow=True, arrowhead=0, arrowcolor='white',
                ax=25 if i != 1 else 0, ay=-25 if i != 1 else -30,
                font=dict(size=14, color='white'),
            )

    if white_xy is not None:
        fig.add_trace(go.Scatter(
            x=[white_xy[0]], y=[white_xy[1]], mode='markers+text', name='白点 W',
            marker=dict(size=10, color='white', symbol='cross-thin',
                        line=dict(color='white', width=2)),
            text=['W'], textposition='top right',
            textfont=dict(size=12, color='white'),
        ))

    fig.add_trace(go.Scatter(
        x=[D65_XY[0]], y=[D65_XY[1]], mode='markers+text', name='D65',
        marker=dict(size=8, color='#FFD700', symbol='diamond',
                    line=dict(color='white', width=1)),
        text=['D65'], textposition='top left',
        textfont=dict(size=11, color='#FFD700'),
    ))

    fig.update_layout(
        title=dict(text='CIE 1931 xy — 所有色域标准', font=dict(size=16)),
        **_DARK_LAYOUT, height=620, width=720,
        xaxis=dict(title='x', range=[-0.02, 0.82], gridcolor='#444',
                   scaleanchor='y', scaleratio=1),
        yaxis=dict(title='y', range=[-0.02, 0.92], gridcolor='#444'),
        legend=dict(x=1.02, y=1, font=dict(size=11)),
        margin=dict(l=60, r=160, t=60, b=60),
    )
    return fig


# ===================== 色点前后对比 =====================
def plot_color_points_compare(pts_before_uv, pts_after_uv, white_before_uv, white_after_uv):
    """R/G/B/W 四个色点调节前后对比 (CIE 1976 u'v')"""
    fig = go.Figure()

    # 舌形轨迹
    fig.add_trace(go.Scatter(
        x=_CIE1976_TONGUE_UV[:, 0], y=_CIE1976_TONGUE_UV[:, 1],
        mode='lines', line=dict(color='#555', width=1), showlegend=False,
    ))
    for pt, lbl in _WAVELENGTH_LABELS_UV:
        fig.add_annotation(x=pt[0], y=pt[1], text=lbl, showarrow=False,
                           font=dict(size=8, color='#777'))

    # D65 参考
    d65_uv = xy_to_uv_arr(D65_XY.reshape(1, 2))[0]
    fig.add_trace(go.Scatter(
        x=[d65_uv[0]], y=[d65_uv[1]], mode='markers+text', name='D65',
        marker=dict(size=7, color='#FFD700', symbol='diamond'),
        text=['D65'], textposition='top left',
        textfont=dict(size=10, color='#FFD700'),
    ))

    # 调节前 (空心圆)
    labels = ['R', 'G', 'B']
    marker_colors_before = ['#FF6666', '#66FF66', '#6666FF']
    for i in range(3):
        fig.add_trace(go.Scatter(
            x=[pts_before_uv[i, 0]], y=[pts_before_uv[i, 1]],
            mode='markers+text', name=f'{labels[i]} (前)',
            marker=dict(size=12, color='rgba(0,0,0,0)',
                        line=dict(color=marker_colors_before[i], width=2)),
            text=[labels[i]], textposition='top right',
            textfont=dict(size=11, color=marker_colors_before[i]),
        ))

    # 调节后 (实心圆)
    for i in range(3):
        fig.add_trace(go.Scatter(
            x=[pts_after_uv[i, 0]], y=[pts_after_uv[i, 1]],
            mode='markers+text', name=f'{labels[i]} (后)',
            marker=dict(size=12, color=marker_colors_before[i],
                        line=dict(color='white', width=1)),
            text=[labels[i]], textposition='bottom left',
            textfont=dict(size=11, color='white'),
        ))
        # 连线
        fig.add_trace(go.Scatter(
            x=[pts_before_uv[i, 0], pts_after_uv[i, 0]],
            y=[pts_before_uv[i, 1], pts_after_uv[i, 1]],
            mode='lines', showlegend=False,
            line=dict(color=marker_colors_before[i], width=1.5, dash='dot'),
        ))

    # 白点对比
    fig.add_trace(go.Scatter(
        x=[white_before_uv[0]], y=[white_before_uv[1]],
        mode='markers+text', name='W (前)',
        marker=dict(size=10, color='rgba(0,0,0,0)',
                    line=dict(color='white', width=2), symbol='cross-open'),
        text=['W前'], textposition='top right',
        textfont=dict(size=11, color='#AAAAAA'),
    ))
    fig.add_trace(go.Scatter(
        x=[white_after_uv[0]], y=[white_after_uv[1]],
        mode='markers+text', name='W (后)',
        marker=dict(size=10, color='white', symbol='cross',
                    line=dict(color='white', width=2)),
        text=['W后'], textposition='bottom left',
        textfont=dict(size=11, color='white'),
    ))
    fig.add_trace(go.Scatter(
        x=[white_before_uv[0], white_after_uv[0]],
        y=[white_before_uv[1], white_after_uv[1]],
        mode='lines', showlegend=False,
        line=dict(color='white', width=1.5, dash='dot'),
    ))

    fig.update_layout(
        title=dict(text="色点对比: 调节前(空心) → 调节后(实心)", font=dict(size=15)),
        **_DARK_LAYOUT, height=550, width=650,
        xaxis=dict(title="u'", range=[-0.02, 0.65], gridcolor='#444',
                   scaleanchor='y', scaleratio=1),
        yaxis=dict(title="v'", range=[-0.02, 0.62], gridcolor='#444'),
        legend=dict(x=1.02, y=1, font=dict(size=10)),
        margin=dict(l=60, r=140, t=50, b=60),
    )
    return fig


def plot_color_points_compare_xy(pts_before_xy, pts_after_xy, white_before_xy, white_after_xy):
    """R/G/B/W 四个色点调节前后对比 (CIE 1931 xy)"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=_CIE1931_TONGUE_XY[:, 0], y=_CIE1931_TONGUE_XY[:, 1],
        mode='lines', line=dict(color='#555', width=1), showlegend=False,
    ))
    for pt, lbl in _WAVELENGTH_LABELS_XY:
        fig.add_annotation(x=pt[0], y=pt[1], text=lbl, showarrow=False,
                           font=dict(size=8, color='#777'))

    fig.add_trace(go.Scatter(
        x=[D65_XY[0]], y=[D65_XY[1]], mode='markers+text', name='D65',
        marker=dict(size=7, color='#FFD700', symbol='diamond'),
        text=['D65'], textposition='top left',
        textfont=dict(size=10, color='#FFD700'),
    ))

    labels = ['R', 'G', 'B']
    clrs = ['#FF6666', '#66FF66', '#6666FF']
    for i in range(3):
        fig.add_trace(go.Scatter(
            x=[pts_before_xy[i, 0]], y=[pts_before_xy[i, 1]],
            mode='markers+text', name=f'{labels[i]} (前)',
            marker=dict(size=12, color='rgba(0,0,0,0)',
                        line=dict(color=clrs[i], width=2)),
            text=[labels[i]], textposition='top right',
            textfont=dict(size=11, color=clrs[i]),
        ))
    for i in range(3):
        fig.add_trace(go.Scatter(
            x=[pts_after_xy[i, 0]], y=[pts_after_xy[i, 1]],
            mode='markers+text', name=f'{labels[i]} (后)',
            marker=dict(size=12, color=clrs[i], line=dict(color='white', width=1)),
            text=[labels[i]], textposition='bottom left',
            textfont=dict(size=11, color='white'),
        ))
        fig.add_trace(go.Scatter(
            x=[pts_before_xy[i, 0], pts_after_xy[i, 0]],
            y=[pts_before_xy[i, 1], pts_after_xy[i, 1]],
            mode='lines', showlegend=False,
            line=dict(color=clrs[i], width=1.5, dash='dot'),
        ))

    fig.add_trace(go.Scatter(
        x=[white_before_xy[0]], y=[white_before_xy[1]],
        mode='markers+text', name='W (前)',
        marker=dict(size=10, color='rgba(0,0,0,0)',
                    line=dict(color='white', width=2), symbol='cross-open'),
        text=['W前'], textposition='top right',
        textfont=dict(size=11, color='#AAAAAA'),
    ))
    fig.add_trace(go.Scatter(
        x=[white_after_xy[0]], y=[white_after_xy[1]],
        mode='markers+text', name='W (后)',
        marker=dict(size=10, color='white', symbol='cross',
                    line=dict(color='white', width=2)),
        text=['W后'], textposition='bottom left',
        textfont=dict(size=11, color='white'),
    ))
    fig.add_trace(go.Scatter(
        x=[white_before_xy[0], white_after_xy[0]],
        y=[white_before_xy[1], white_after_xy[1]],
        mode='lines', showlegend=False,
        line=dict(color='white', width=1.5, dash='dot'),
    ))

    fig.update_layout(
        title=dict(text='色点对比: 调节前(空心) → 调节后(实心)', font=dict(size=15)),
        **_DARK_LAYOUT, height=550, width=650,
        xaxis=dict(title='x', range=[-0.02, 0.82], gridcolor='#444',
                   scaleanchor='y', scaleratio=1),
        yaxis=dict(title='y', range=[-0.02, 0.92], gridcolor='#444'),
        legend=dict(x=1.02, y=1, font=dict(size=10)),
        margin=dict(l=60, r=140, t=50, b=60),
    )
    return fig


# ===================== 色域指标柱状图 =====================
def plot_gamut_comparison_table(results):
    gamut_names = list(results.keys())
    metrics = ['coverage_xy', 'overlap_xy', 'tor_xy']
    labels = ['覆盖率', '重合度', '三角形重合度(TOR)']
    colors_bar = ['#4488FF', '#44CC88', '#FF8844']

    fig = go.Figure()
    for metric, label, color in zip(metrics, labels, colors_bar):
        vals = [results[g][metric] for g in gamut_names]
        fig.add_trace(go.Bar(
            name=label, x=gamut_names, y=vals,
            marker_color=color, text=[f'{v:.1%}' for v in vals],
            textposition='auto',
        ))

    fig.update_layout(
        title='CIE 1931 xy 色域指标对比',
        barmode='group', **_DARK_LAYOUT, height=400,
        xaxis=dict(gridcolor='#333'),
        yaxis=dict(title='比例', gridcolor='#333', range=[0, max(1.5, max(
            max(results[g]['coverage_xy'] for g in gamut_names),
            max(results[g]['tor_xy'] for g in gamut_names)
        ) * 1.1)]),
    )
    return fig


# ===================== CIE 1976 u'v' 色度图 (colour-science) =====================
def plot_cie1976_uv_colourscience(tri_before_uv=None, tri_after_uv=None,
                                   white_before_uv=None, white_after_uv=None,
                                   title="CIE 1976 u'v'",
                                   show_gamuts=None, show_rgb=True, show_d65=True, show_white=True):
    """用 colour-science 绘制 CIE 1976 u'v' 色度图，支持调节前后对比
    返回 matplotlib Figure
    """
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False
    import matplotlib.pyplot as plt
    import colour.plotting as cp

    fig, ax = cp.plot_chromaticity_diagram_CIE1976UCS(
        show_diagram_colours=True,
        show_spectral_locus=True,
        figure_size=(7, 6),
    )

    # 标准色域三角形
    gamut_styles = {
        'NTSC':      {'color': '#8B008B', 'lw': 1.0, 'ls': '--'},
        'BT709':     {'color': '#CC0000', 'lw': 1.2, 'ls': '--'},
        'DCI-P3':    {'color': '#006400', 'lw': 1.2, 'ls': '--'},
        'Adobe RGB': {'color': '#228B22', 'lw': 1.0, 'ls': '--'},
        'REC.2020':  {'color': '#008B8B', 'lw': 1.2, 'ls': '--'},
    }
    gamut_labels = {
        'NTSC': 'NTSC', 'BT709': 'BT709 / sRGB', 'DCI-P3': 'DCI-P3',
        'Adobe RGB': 'Adobe RGB', 'REC.2020': 'BT.2020',
    }

    for gname, pts_uv in GAMUTS_UV.items():
        if show_gamuts is not None and gname not in show_gamuts:
            continue
        closed = np.vstack([pts_uv, pts_uv[0]])
        style = gamut_styles.get(gname, {'color': 'gray', 'lw': 1, 'ls': '--'})
        ax.plot(closed[:, 0], closed[:, 1],
                color=style['color'], linewidth=style['lw'], linestyle=style['ls'],
                label=gamut_labels.get(gname, gname), zorder=3)

    # D65 白点
    if show_d65:
        d65_uv = xy_to_uv_arr(D65_XY.reshape(1, 2))[0]
        ax.scatter([d65_uv[0]], [d65_uv[1]], c='gold', marker='*', s=120,
                   edgecolors='black', linewidths=0.5, zorder=6, label='D65')

    # 调节前 (白色虚线)
    if tri_before_uv is not None and show_rgb:
        closed_b = np.vstack([tri_before_uv, tri_before_uv[0]])
        ax.plot(closed_b[:, 0], closed_b[:, 1],
                color='white', linewidth=1.8, linestyle='--', zorder=4,
                label='measurement (before)')
        ax.scatter(tri_before_uv[:, 0], tri_before_uv[:, 1],
                   c=['#FF4444', '#44FF44', '#4488FF'], s=30,
                   edgecolors='white', linewidths=0.8, zorder=5)

    # 调节后 (白色实线)
    if tri_after_uv is not None and show_rgb:
        closed_a = np.vstack([tri_after_uv, tri_after_uv[0]])
        ax.plot(closed_a[:, 0], closed_a[:, 1],
                color='white', linewidth=2.2, linestyle='-', zorder=4,
                label='measurement (after)')
        ax.scatter(tri_after_uv[:, 0], tri_after_uv[:, 1],
                   c=['#FF4444', '#44FF44', '#4488FF'], s=50,
                   edgecolors='white', linewidths=1.0, zorder=5)
        for i, lbl in enumerate(['R', 'G', 'B']):
            ax.annotate(lbl, (tri_after_uv[i, 0], tri_after_uv[i, 1]),
                        textcoords='offset points', xytext=(8, 6),
                        fontsize=11, fontweight='bold', color='white',
                        bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.6),
                        zorder=6)

    if white_after_uv is not None and show_white:
        ax.scatter([white_after_uv[0]], [white_after_uv[1]],
                   c='white', marker='+', s=80, linewidths=2, zorder=6)
        ax.annotate('W', (white_after_uv[0], white_after_uv[1]),
                    textcoords='offset points', xytext=(8, 6),
                    fontsize=10, fontweight='bold', color='white',
                    bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.6),
                    zorder=6)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    ax.legend(loc='lower right', fontsize=8, framealpha=0.8,
              facecolor='#222', edgecolor='#555', labelcolor='white')
    ax.set_xlabel("CIE u'", fontsize=11)
    ax.set_ylabel("CIE v'", fontsize=11)

    fig.tight_layout()
    return fig
