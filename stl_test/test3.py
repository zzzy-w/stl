import numpy as np
from stl import mesh
from PIL import Image
import glfw
from OpenGL.GL import *
from OpenGL.GLU import *
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 或 ['SimHei','SimSun']
matplotlib.rcParams['axes.unicode_minus'] = False             # 解决负号显示为方块
# ----------------------------
# 用户输入
# ----------------------------
stl_file = 'D:/yzy/master/ship/source_yanqing/stl/DDG-104.STL'
window_size = 512  # 渲染窗口大小
# SAR 图像路径（按需修改）
sar_image_file = r'D:\yzy\master\ship\shujuji\Data\Data_rcs\dataresize\Ku512\DDG104\DDG-104-频率17GHz-带宽300MHz-俯仰角20度-方位角0度-极化-垂直极化.png'
# 斜视角（与论文 M_bp 一致，单位：度）
theta_sq_deg = 70.0

# 仅实现论文该段：与 SAR 预处理无关，移除

# ----------------------------
# 读取 STL 并旋转
# ----------------------------
ship_mesh = mesh.Mesh.from_file(stl_file)
V = ship_mesh.vectors.reshape(-1,3).astype(np.float32)
F = np.arange(len(V)).reshape(-1,3)



# ----------------------------
# 可视化 STL 模型
# ----------------------------
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.set_box_aspect([1, 1, 0.5])  # 控制纵深比例

# 从 STL 中取出所有三角面
faces = [V[f] for f in F]

# 创建多边形集合
mesh_collection = Poly3DCollection(faces, alpha=0.8, facecolor='lightgray', edgecolor='k', linewidth=0.2)
ax.add_collection3d(mesh_collection)

# 自动调整显示范围
scale = V.flatten()
ax.auto_scale_xyz(scale, scale, scale)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('STL Ship Model Visualization')

plt.show()



# 论文该段未涉及姿态角，这里不做旋转
V_radar = V.copy()

# ----------------------------
# 模型居中与视体参数（正交投影）
# ----------------------------
centroid = V_radar.mean(axis=0).astype(np.float32)
V_centered = (V_radar - centroid).astype(np.float32)
extents = np.ptp(V_centered, axis=0).astype(np.float32)
CW = float(max(extents[0], 1e-3) * 1.2)
CH = float(max(extents[1], 1e-3) * 1.2)
depth_half = float(max(extents[2], 1e-3) * 0.6)
margin = max(1.0, 0.1 * (CW + CH) * 0.5)
# 将模型整体沿 -Z 推到相机前方 d_cam 位置（模型视空间 z 约在 [-depth_half, depth_half]）
d_cam = depth_half + margin
near = d_cam - (depth_half + margin)  # > 0
far  = d_cam + (depth_half + margin)

# ----------------------------
# STL 初始可视化（预览）
# ----------------------------
fig = plt.figure(figsize=(6,5))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(V_centered[::50,0], V_centered[::50,1], V_centered[::50,2], s=1)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('STL 预览（居中坐标系）')
plt.tight_layout()
plt.show()

# ----------------------------
# GLFW 初始化
# ----------------------------
if not glfw.init():
    raise Exception("GLFW 初始化失败")

glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
window = glfw.create_window(window_size, window_size, "Offscreen", None, None)
glfw.make_context_current(window)

# ----------------------------
# OpenGL 配置
# ----------------------------
glEnable(GL_DEPTH_TEST)
glClearColor(0.,0.,0.,1.)
glViewport(0,0,window_size,window_size)
glDisable(GL_CULL_FACE)

# 光源方向（论文中 s_hat）
light_dir = np.array([0.,0.,1.], dtype=np.float32)
light_dir /= np.linalg.norm(light_dir)

# ----------------------------
# 投影和观察矩阵（正交投影 + 沿 -Z 平移）
# ----------------------------
glMatrixMode(GL_PROJECTION)
glLoadIdentity()
glOrtho(-CW/2.0, CW/2.0, -CH/2.0, CH/2.0, near, far)
glMatrixMode(GL_MODELVIEW)
glLoadIdentity()
glTranslatef(0.0, 0.0, -d_cam)

# ----------------------------
# 绘制 STL 并计算每个面亮度
# ----------------------------
glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

face_normals = []
face_intensity = []

glBegin(GL_TRIANGLES)
for tri in V_centered.reshape(-1,3,3):
    v0, v1, v2 = tri
    normal = np.cross(v1-v0, v2-v0)
    norm_len = np.linalg.norm(normal)
    if norm_len > 0:
        normal /= norm_len
    else:
        normal = np.array([0.,0.,1.], dtype=np.float32)
    # 论文：LB = |n · ŝ_z| 或仅对 n·ŝ_z>0 的被照亮表面计入。
    # 这里采用标准朗伯余弦项：LB = max(0, n·ŝ_z)
    intensity = max(0., float(np.dot(normal, light_dir)))
    face_normals.append(normal)
    face_intensity.append(intensity)
    # 使用蓝色通道表达亮度
    glColor3f(0.0, 0.0, intensity)
    for v in tri:
        glVertex3f(*v)
glEnd()
glFlush()

# ----------------------------
# 读取 z-buffer 与颜色缓冲，用蓝通道作为被照亮掩膜
# ----------------------------
z_buffer = glReadPixels(0,0,window_size,window_size,GL_DEPTH_COMPONENT,GL_FLOAT)
z_buffer = np.array(z_buffer, dtype=np.float32).reshape(window_size, window_size)

rgb_buffer = glReadPixels(0,0,window_size,window_size,GL_RGB,GL_FLOAT)
rgb_buffer = np.array(rgb_buffer, dtype=np.float32).reshape(window_size, window_size, 3)
blue = rgb_buffer[:,:,2]

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.title("Depth (z-buffer)")
plt.imshow(z_buffer, cmap='gray')
plt.colorbar(label='Depth')
plt.subplot(1,2,2)
plt.title("Blue channel (LB)")
plt.imshow(blue, cmap='Blues')
plt.colorbar(label='LB')
plt.tight_layout()
plt.show()

# ----------------------------
# 精确反投影：gluUnProject（保留论文矩阵法为注释）
# ----------------------------
model_mat = glGetDoublev(GL_MODELVIEW_MATRIX)
proj_mat = glGetDoublev(GL_PROJECTION_MATRIX)
viewport = glGetIntegerv(GL_VIEWPORT)

depth = z_buffer.astype(np.float32)
mask = (blue > 0.0) & (depth < 1.0)
rows, cols = np.where(mask)

point_list = []
for r, c in zip(rows, cols):
    win_x = float(c) + 0.5
    win_y = float(viewport[3] - 1 - r) + 0.5
    win_z = float(depth[r, c])
    xw, yw, zw = gluUnProject(win_x, win_y, win_z, model_mat, proj_mat, viewport)
    point_list.append((xw, yw, zw))

point_cloud = np.array(point_list, dtype=np.float64) if len(point_list)>0 else np.zeros((0,3), dtype=np.float64)

# 论文矩阵方法（注释留存，可随时切换）：
# 正交投影下可解析反投影：
# SW, SH = float(window_size), float(window_size)
# xs, ys = np.meshgrid(np.arange(window_size, dtype=np.float32), np.arange(window_size, dtype=np.float32))
# ys_flipped = (SH - 1.0) - ys
# X = ( (xs + 0.5) / SW - 0.5 ) * CW
# Y = ( (ys_flipped + 0.5) / SH - 0.5 ) * CH
# depth = z_buffer.astype(np.float32)
# ndc_z = depth * 2.0 - 1.0
# A = 2.0 / (near - far)
# B = -(near + far) / (near - far)
# z_eye = (ndc_z - B) / A
# Z = z_eye + d_cam
# mask = (blue > 0.0) & (depth < 1.0)
# Xv = X[mask].reshape(-1,1)
# Yv = Y[mask].reshape(-1,1)
# Zv = Z[mask].reshape(-1,1)
# point_cloud = np.concatenate([Xv, Yv, Zv], axis=1) if Xv.size>0 else np.zeros((0,3), dtype=np.float32)

# ----------------------------
# 论文矩阵方法（可用注释）：
# 使用正交投影时，可把上式改写为矩阵形式 world = pinv(M_map) * [xs,ys,zs,1]^T
#
# 示例见前述解析推导的等价实现

# ----------------------------
# 斜视角投影到 SAR 成像平面： (r, h) = M_bp * (X, Y, Z)
# ----------------------------
#############################################################################
# theta = np.deg2rad(theta_sq_deg)
# M_bp = np.array([
#     [-np.sin(theta), 0.0, -np.cos(theta)],
#     [ np.cos(theta), 0.0,  np.sin(theta)],
# ], dtype=np.float32)
#
# if point_cloud.shape[0] == 0:
#     rh = np.zeros((0,2), dtype=np.float32)
# else:
#     rh = (M_bp @ point_cloud.T).T.astype(np.float32)  # N x 2  (r,h)
#############################################################################
theta_deg= 180
phi_deg = 0
def rotation_matrix(phi_deg, theta_deg):#计算得到rhv
    phi = np.deg2rad(phi_deg)
    theta = np.deg2rad(90 - theta_deg)
    Rz = np.array([[np.cos(phi), -np.sin(phi), 0.],
                   [np.sin(phi),  np.cos(phi), 0.],
                   [0.,0.,1.]])
    Ry = np.array([[ np.sin(theta), 0., -np.cos(theta)],
                   [0.,1.,0.],
                   [ np.cos(theta),0.,np.sin(theta)]])
    return Ry @ Rz

R_TR = rotation_matrix(phi_deg, theta_deg)
V_radar = (R_TR @ V.T).T
rh = V_radar[:, :2]

#############################################################################
# ----------------------------
# 读取 SAR 图像，并将 (r,h) 线性映射到像素坐标，双线性采样
# 说明：若你有真实的米级/角度标定，请替换为物理坐标→像素的标定关系
# ----------------------------
sar_img = np.array(Image.open(sar_image_file).convert('L'), dtype=np.float32)
H, W = sar_img.shape
# 归一化到 [0,1]
if sar_img.max() > 0:
    sar_norm = sar_img / sar_img.max()
else:
    sar_norm = sar_img

def bilinear_sample(img: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    h, w = img.shape
    r0 = np.floor(row).astype(np.int32)
    c0 = np.floor(col).astype(np.int32)
    r1 = np.clip(r0 + 1, 0, h - 1)
    c1 = np.clip(c0 + 1, 0, w - 1)
    dr = (row - r0).astype(np.float32)
    dc = (col - c0).astype(np.float32)
    Ia = img[np.clip(r0,0,h-1), np.clip(c0,0,w-1)]
    Ib = img[np.clip(r0,0,h-1), c1]
    Ic = img[r1, np.clip(c0,0,w-1)]
    Id = img[r1, c1]
    top = Ia * (1 - dc) + Ib * dc
    bottom = Ic * (1 - dc) + Id * dc
    return top * (1 - dr) + bottom * dr

if rh.shape[0] > 0:
    r = rh[:,0]
    h = rh[:,1]
    # 将 (r,h) 映射到图像像素范围：独立线性缩放到 [0..W-1],[0..H-1]
    r_min, r_max = float(r.min()), float(r.max())
    h_min, h_max = float(h.min()), float(h.max())
    # 避免除零
    r_span = r_max - r_min if r_max > r_min else 1.0
    h_span = h_max - h_min if h_max > h_min else 1.0
    cols = (r - r_min) / r_span * (W - 1)
    # 图像行坐标向下为正，这里将 h_max 映到第 0 行，h_min 映到最后一行
    rows = (h_max - h) / h_span * (H - 1)
    # 有效像素掩膜
    valid = (rows >= 0) & (rows <= H - 1) & (cols >= 0) & (cols <= W - 1)
    sampled = np.zeros(r.shape, dtype=np.float32)
    if np.any(valid):
        sampled[valid] = bilinear_sample(sar_norm, rows[valid], cols[valid])
else:
    sampled = np.zeros(0, dtype=np.float32)

# ----------------------------
# 可视化：
# 1) SAR 图像上叠加 (r,h) 投影点
# 2) 点云按 SAR 取样强度着色
# ----------------------------
plt.figure(figsize=(6,5))
plt.imshow(sar_norm, cmap='gray')
if rh.shape[0] > 0:
    plt.scatter(cols, rows, s=1, c='r', alpha=0.5)
plt.title('SAR 图像与 (r,h) 投影点')
plt.tight_layout()
plt.show()

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
if point_cloud.shape[0] > 0:
    colors = sampled if sampled.size > 0 else None
    if colors is not None and colors.size == point_cloud.shape[0]:
        sc = ax.scatter(point_cloud[::50,0], point_cloud[::50,1], point_cloud[::50,2], s=1, c=colors[::50], cmap='viridis')
        plt.colorbar(sc, ax=ax, label='Is(r,h)')
    else:
        ax.scatter(point_cloud[::50,0], point_cloud[::50,1], point_cloud[::50,2], s=1)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('点云按 SAR 强度着色')
plt.tight_layout()
plt.show()

glfw.terminate()
