import numpy as np
from stl import mesh
from PIL import Image
import glfw
from OpenGL.GL import *
from OpenGL.GLU import *
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ----------------------------
# 用户输入
# ----------------------------
stl_file = 'D:/yzy/master/ship/source_yanqing/stl/DDG-104.STL'
window_size = 512
sar_image_file = r'D:\yzy\master\ship\shujuji\Data\Data_rcs\dataresize\Ku512\DDG104\DDG-104-频率17GHz-带宽300MHz-俯仰角20度-方位角0度-极化-垂直极化.png'

# ----------------------------
# 读取 STL
# ----------------------------
ship_mesh = mesh.Mesh.from_file(stl_file)
V = ship_mesh.vectors.reshape(-1,3).astype(np.float32)
F = np.arange(len(V)).reshape(-1,3)

# ----------------------------
# 可视化 STL（真实比例）
# ----------------------------
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

faces = [V[f] for f in F]
mesh_collection = Poly3DCollection(faces, alpha=0.8, facecolor='lightgray', edgecolor='k', linewidth=0.2)
ax.add_collection3d(mesh_collection)

# 自动缩放 + 保持真实比例
xlim = [V[:,0].min(), V[:,0].max()]
ylim = [V[:,1].min(), V[:,1].max()]
zlim = [V[:,2].min(), V[:,2].max()]
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.set_zlim(zlim)
ax.set_box_aspect([xlim[1]-xlim[0], ylim[1]-ylim[0], zlim[1]-zlim[0]])

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('STL Ship Model Visualization')
plt.tight_layout()
plt.show()

# ----------------------------
# 模型居中
# ----------------------------
V_centered = V - V.mean(axis=0)
extents = np.ptp(V_centered, axis=0)
CW = float(max(extents[0], 1e-3) * 1.2)
CH = float(max(extents[1], 1e-3) * 1.2)
depth_half = float(max(extents[2], 1e-3) * 0.6)
margin = max(1.0, 0.1*(CW+CH)*0.5)
d_cam = depth_half + margin
near = d_cam - (depth_half + margin)
far  = d_cam + (depth_half + margin)

# ----------------------------
# 预览点云
# ----------------------------
fig = plt.figure(figsize=(6,5))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(V_centered[::50,0], V_centered[::50,1], V_centered[::50,2], s=1)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('STL 预览（居中坐标系）')

# 自动按数据范围设置真实比例
xlim = [V_centered[:,0].min(), V_centered[:,0].max()]
ylim = [V_centered[:,1].min(), V_centered[:,1].max()]
zlim = [V_centered[:,2].min(), V_centered[:,2].max()]
ax.set_box_aspect([xlim[1]-xlim[0], ylim[1]-ylim[0], zlim[1]-zlim[0]])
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

glEnable(GL_DEPTH_TEST)
glClearColor(0.,0.,0.,1.)
glViewport(0,0,window_size,window_size)
glDisable(GL_CULL_FACE)

light_dir = np.array([0.,0.,1.], dtype=np.float32)
light_dir /= np.linalg.norm(light_dir)

glMatrixMode(GL_PROJECTION)
glLoadIdentity()
glOrtho(-CW/2, CW/2, -CH/2, CH/2, near, far)
glMatrixMode(GL_MODELVIEW)
glLoadIdentity()
glTranslatef(0.0,0.0,-d_cam)

# ----------------------------
# 渲染 STL 并计算亮度
# ----------------------------
glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
glBegin(GL_TRIANGLES)
for tri in V_centered.reshape(-1,3,3):
    v0, v1, v2 = tri
    n = np.cross(v1-v0, v2-v0)
    n_norm = np.linalg.norm(n)
    if n_norm > 0:
        n /= n_norm
    else:
        n = np.array([0.,0.,1.], dtype=np.float32)
    intensity = max(0., float(np.dot(n, light_dir)))
    glColor3f(0.,0.,intensity)
    for v in tri:
        glVertex3f(*v)
glEnd()
glFlush()

z_buffer = np.array(glReadPixels(0,0,window_size,window_size,GL_DEPTH_COMPONENT,GL_FLOAT), dtype=np.float32).reshape(window_size,window_size)
rgb_buffer = np.array(glReadPixels(0,0,window_size,window_size,GL_RGB,GL_FLOAT), dtype=np.float32).reshape(window_size,window_size,3)
blue = rgb_buffer[:,:,2]

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.imshow(z_buffer, cmap='gray')
plt.colorbar(label='Depth')
plt.title("Depth (z-buffer)")
plt.subplot(1,2,2)
plt.imshow(blue, cmap='Blues')
plt.colorbar(label='LB')
plt.title("Blue channel (LB)")
plt.tight_layout()
plt.show()

# ----------------------------
# 精确反投影
# ----------------------------
model_mat = glGetDoublev(GL_MODELVIEW_MATRIX)
proj_mat = glGetDoublev(GL_PROJECTION_MATRIX)
viewport = glGetIntegerv(GL_VIEWPORT)

mask = (blue>0.0) & (z_buffer<1.0)
rows, cols = np.where(mask)
point_list = []
for r,c in zip(rows,cols):
    xw, yw, zw = gluUnProject(float(c)+0.5, float(viewport[3]-1-r)+0.5, float(z_buffer[r,c]), model_mat, proj_mat, viewport)
    point_list.append((xw,yw,zw))
point_cloud = np.array(point_list, dtype=np.float64) if point_list else np.zeros((0,3), dtype=np.float64)

# ----------------------------
# 斜视角投影 (r,h)
# ----------------------------
theta_deg = 180
phi_deg = 0
def rotation_matrix(phi_deg, theta_deg):
    phi = np.deg2rad(phi_deg)
    theta = np.deg2rad(90 - theta_deg)
    Rz = np.array([[np.cos(phi), -np.sin(phi),0.],
                   [np.sin(phi), np.cos(phi),0.],
                   [0.,0.,1.]])
    Ry = np.array([[np.sin(theta),0.,-np.cos(theta)],
                   [0.,1.,0.],
                   [np.cos(theta),0.,np.sin(theta)]])
    return Ry @ Rz
R_TR = rotation_matrix(phi_deg, theta_deg)
V_radar = (R_TR @ V.T).T
rh = V_radar[:,:2]

# ----------------------------
# 读取 SAR 图像并映射 (r,h)
# ----------------------------

sar_img = np.array(Image.open(sar_image_file).convert('L'), dtype=np.float32)
H,W = sar_img.shape

# 归一化到 [0,1]
if sar_img.max() > 0:
    sar_norm = sar_img / sar_img.max()
else:
    sar_norm = sar_img

# ----------------------------
# 船参数
# ----------------------------
ship_length = 160.0  # m
ship_width  = 22.0   # m
resolution  = 3.0    # m/pixel

# 计算船对应的像素大小
ship_len_px = int(np.round(ship_length / resolution))
ship_wid_px = int(np.round(ship_width / resolution))

# 计算裁剪范围（船在正中间）
center_row = H // 2
center_col = W // 2

row_start = max(center_row - ship_wid_px // 2, 0)
row_end   = min(center_row + ship_wid_px // 2, H)
col_start = max(center_col - ship_len_px // 2, 0)
col_end   = min(center_col + ship_len_px // 2, W)

# ----------------------------
# 裁剪 SAR 图像
# ----------------------------
sar_crop = sar_norm[row_start:row_end, col_start:col_end]

# ----------------------------
# 可视化
# ----------------------------
plt.figure(figsize=(8,4))
plt.imshow(sar_crop, cmap='gray', origin='upper', extent=[0, ship_length, 0, ship_width])
plt.xlabel('Range (m)')
plt.ylabel('Azimuth (m)')
plt.title('Cropped SAR Image Around Ship')
plt.axis('equal')  # 保持比例
plt.colorbar(label='Normalized Intensity')
plt.show()

sar_norm = sar_crop
H,W = sar_norm.shape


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
# 可视化 SAR 与投影点
plt.figure(figsize=(6,5))
plt.imshow(sar_norm, cmap='gray', origin='upper')  # origin='upper' 保证行坐标向下为正
if rh.shape[0] > 0:
    plt.scatter(cols, rows, s=1, c='r', alpha=0.5)
plt.title('SAR 图像与 (r,h) 投影点')
plt.axis('equal')  # ✅ 保持 x,y 比例一致
plt.tight_layout()
plt.show()



# ----------------------------
# 点云可视化（按 SAR 强度着色）
# ----------------------------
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
