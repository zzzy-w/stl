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
phi_deg = 0
theta_deg = 30
window_size = 512  # 渲染窗口大小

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
ax.scatter(V_centered[::200,0], V_centered[::200,1], V_centered[::200,2], s=1)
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
# 可视化点云
# ----------------------------
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(point_cloud[::50,0], point_cloud[::50,1], point_cloud[::50,2], s=1)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
plt.title("3D 点云 (论文流程)")
plt.show()

glfw.terminate()
