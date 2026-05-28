# -*- coding: utf-8 -*-
"""从 xlsm 提取关键数据到 CSV (pandas 版，速度快)"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd

SRC = os.path.join(os.path.dirname(__file__), '..', 'RGB_BGB_BG_v2.1.xlsm')
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
os.makedirs(DATA_DIR, exist_ok=True)

print(f'打开 {SRC} ...')

# ---------- 1. CIE 1931 CMF ----------
print('1. CIE 1931 CMF ...')
df = pd.read_excel(SRC, sheet_name='CIE1931颜色匹配函数-静态', header=None, usecols='A,I:K', skiprows=4, nrows=401)
df.columns = ['wavelength', 'x_bar', 'y_bar', 'z_bar']
df.to_csv(os.path.join(DATA_DIR, 'cie1931_cmf.csv'), index=False)
print('  OK')

# ---------- 2. RGB 光谱 ----------
print('2. RGB 光谱 ...')
df2 = pd.read_excel(SRC, sheet_name='整机光谱模拟', header=None, usecols='A:D', skiprows=2, nrows=401)
df2.columns = ['wavelength', 'R', 'G', 'B']
df2.to_csv(os.path.join(DATA_DIR, 'rgb_spectrum.csv'), index=False)
print('  OK')

# ---------- 3. 静态色域计算 ----------
print('3. 静态色域计算 ...')
from openpyxl import load_workbook
wb = load_workbook(SRC, read_only=True, data_only=True)
ws3 = wb['静态色域计算']
in_coords = {
    'White_x': ws3.cell(4, 1).value, 'White_y': ws3.cell(4, 2).value,
    'Red_x': ws3.cell(4, 3).value,   'Red_y': ws3.cell(4, 4).value,
    'Green_x': ws3.cell(4, 5).value, 'Green_y': ws3.cell(4, 6).value,
    'Blue_x': ws3.cell(4, 7).value,  'Blue_y': ws3.cell(4, 8).value,
}
gamuts = {}
labels = [('NTSC', 3), ('BT709', 6), ('DCI-P3', 9), ('Adobe RGB', 12), ('REC.2020', 15)]
for label, row in labels:
    gamuts[label] = {
        'coverage_xy': ws3.cell(row, 12).value,
        'coverage_uv': ws3.cell(row, 13).value,
        'overlap_xy': ws3.cell(row+1, 12).value,
        'overlap_uv': ws3.cell(row+1, 13).value,
        'tor_xy': ws3.cell(row+2, 12).value,
        'tor_uv': ws3.cell(row+2, 13).value,
    }
rows = [{'type': 'coords', **in_coords}]
rows += [{'type': 'gamut', 'name': k, **v} for k, v in gamuts.items()]
pd.DataFrame(rows).to_csv(os.path.join(DATA_DIR, 'gamut_calc.csv'), index=False)
wb.close()
print('  OK')

# ---------- 4. OC 穿透频谱 ----------
print('4. OC 穿透频谱 ...')
df4 = pd.read_excel(SRC, sheet_name='OC穿透频谱', header=None, usecols='A:E', skiprows=2, nrows=401)
df4.columns = ['wavelength', 'W', 'R', 'G', 'B']
df4.to_csv(os.path.join(DATA_DIR, 'oc_spectrum.csv'), index=False)
print('  OK')

# ---------- 5. 背光频谱库 (前10个) ----------
print('5. 背光频谱库 ...')
wb2 = load_workbook(SRC, read_only=True, data_only=True)
ws5 = wb2['背光频谱库']
headers = []
for c in range(2, 12):
    h = ws5.cell(1, c).value
    if h:
        headers.append((c, str(h)))
wl5 = []
rows5 = {h: [] for _, h in headers}
for r in range(6, 412):
    wl5.append(ws5.cell(r, 1).value)
    for ci, h in headers:
        rows5[h].append(ws5.cell(r, ci).value)
lib_df = pd.DataFrame({'wavelength': wl5, **rows5})
lib_df.to_csv(os.path.join(DATA_DIR, 'backlight_library.csv'), index=False)
wb2.close()
print(f'  OK ({len(headers)} spectrums)')

print('\n所有数据提取完成！')
