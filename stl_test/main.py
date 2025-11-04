import numpy as np
from stl import mesh
from PIL import Image
import glfw
from OpenGL.GL import *
from OpenGL.GLU import *
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ----------------------------
# 用户输入
# ----------------------------
stl_file = 'D:/yzy/master/ship/source_yanqing/stl/DDG-104.STL'
sar_image_file = 'D:\yzy\master\ship\shujuji\Data\Data_rcs\dataresize\Ku512\DDG104\DDG-104-频率17GHz-带宽300MHz-俯仰角20度-方位角0度-极化-垂直极化.png'  # <-- 留出SAR图像路径
phi_deg = 0
theta_deg = 30
window_size = 1024


#----------------------------
# 读取 SAR 图像
# ----------------------------

# 读取 SAR 幅度图像（灰度）
sar_img = np.array(Image.open(sar_image_file).convert('L')).astype(np.float32)
sar_img = sar_img / sar_img.max()  # 步骤1：幅度归一化

# 步骤2：转换为 dB 量级
epsilon = 1e-8  # 避免 log(0)
IdB = 20 * np.log10(sar_img + epsilon)

# 步骤3：阈值检测，生成强散射图 Iss
d = 60        # 动态范围
Tss = -50     # 阈值（> -50 dB）
threshold = Tss - d  # 对应公式中的 “Tss - d”

Iss = np.where(IdB >= threshold, IdB, -d)  # 满足条件保留 IdB，否则置为 -d

# 可视化检查
import matplotlib.pyplot as plt
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.title("IdB (SAR 图像, dB)")
plt.imshow(IdB, cmap='gray')
plt.colorbar(label='dB')

plt.subplot(1,2,2)
plt.title("Iss (舰船强散射图)")
plt.imshow(Iss, cmap='gray')
plt.colorbar(label='dB')
plt.tight_layout()
plt.show()

# 输出尺寸信息
sar_height, sar_width = Iss.shape
print(f"SAR 图像大小: {sar_width}x{sar_height}")


sar_img = Iss
# ----------------------------
# 读取 STL 并旋转到雷达坐标系
# ----------------------------
ship_mesh = mesh.Mesh.from_file(stl_file)
V = ship_mesh.vectors.reshape(-1,3)#三角面顶点表[3N,3]，把 (N, 3, 3) 展平成 (3N, 3)，每行是一个顶点坐标，三行是一个三角面的三个顶点坐标
F = np.arange(len(V)).reshape(-1,3)#面表[N,3]每一行代表一个三角面，包含它的三个顶点在 V 中的索引

def rotation_matrix(phi_deg, theta_deg):
    phi = np.deg2rad(phi_deg)
    theta = np.deg2rad(90 - theta_deg)
    Rz = np.array([[np.cos(phi), -np.sin(phi), 0],
                   [np.sin(phi),  np.cos(phi), 0],
                   [0,0,1]])
    Ry = np.array([[ np.sin(theta), 0, -np.cos(theta)],
                   [0,1,0],
                   [ np.cos(theta),0,np.sin(theta)]])
    return Ry @ Rz

R_TR = rotation_matrix(phi_deg, theta_deg)
V_radar = (R_TR @ V.T).T

# ----------------------------
# GPU Z-Buffer 可见性判断
# ----------------------------
#根据面编号fid，给三维模型每个表面赋颜色
visible_ids = set()
face_colors = {}
for i in range(len(F)):
    fid = i
    r = ((fid & 0xFF0000) >> 16) / 255.0
    g = ((fid & 0x00FF00) >> 8) / 255.0
    b = (fid & 0x0000FF) / 255.0
    face_colors[fid] = (r,g,b)

# ----------------------------
# GLFW 初始化
# ----------------------------
if not glfw.init():
    raise Exception("GLFW 初始化失败")

glfw.window_hint(glfw.VISIBLE, glfw.FALSE)  # 隐藏窗口
window = glfw.create_window(window_size, window_size, "Offscreen", None, None)
glfw.make_context_current(window)


# 雷达参数
# 例如：世界坐标下的位置（单位：米）
# radar_pos  = np.array([-60250, 28250,-23950])  # 雷达位置
# target_pos = np.array([-11300, 0, 50])      # 目标中心（舰船中心）
radar_pos  = np.array([-23950,-60250, 28250])  # 雷达位置
target_pos = np.array([50,-11300, 0 ])      # 目标中心（舰船中心）
up_dir     = np.array([0.0, 0.0, 1.0])          # 世界坐标系Y轴为“上”

# 探测深度范围
dist = np.linalg.norm(radar_pos - target_pos)
near = 0.2 * dist   # 雷达到目标距离的 80%
far  = 1.5 * dist   # 雷达到目标距离的 120%


# 成像参数
fov = 30 # 波束角
aspect = 1 # 成像画幅比，长宽比

# ----------------------------
# OpenGL 渲染到 framebuffer
# ----------------------------
glViewport(0, 0, window_size, window_size)

# 设置透视投影矩阵
glMatrixMode(GL_PROJECTION)
glLoadIdentity()
gluPerspective(fov, aspect, near, far)

# 切换到模型视图矩阵
glMatrixMode(GL_MODELVIEW)
glLoadIdentity()

# 直接使用世界坐标定义的雷达与目标
gluLookAt(
    radar_pos[0], radar_pos[1], radar_pos[2],   # 视点（雷达位置）
    target_pos[0], target_pos[1], target_pos[2], # 观察目标（舰船中心）
    up_dir[0], up_dir[1], up_dir[2]              # 世界上方向
)

# 开启深度测试
glEnable(GL_DEPTH_TEST)
glClearColor(0, 0, 0, 1)
glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

glEnable(GL_DEPTH_TEST)
glClearColor(0,0,0,1)
glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

glBegin(GL_TRIANGLES)
for fid, f in enumerate(F):
    glColor3f(*face_colors[fid])
    for idx in f:
        glVertex3f(*V_radar[idx])
glEnd()
glFlush()

# ----------------------------
# 读取 framebuffer
# ----------------------------
pixels = glReadPixels(0,0,window_size,window_size,GL_RGB,GL_FLOAT)
pixels = np.array(pixels).reshape(window_size,window_size,3)

for i in range(window_size):
    for j in range(window_size):
        r,g,b = pixels[i,j]
        fid = (int(r*255)<<16) + (int(g*255)<<8) + int(b*255)
        if fid < len(F):
            visible_ids.add(fid)

glfw.terminate()

# ----------------------------
# 可见面片质心
# ----------------------------
ns = sorted(list(visible_ids))
centroids = []
for fid in ns:
    tri = V_radar[F[fid]]
    centroid = np.mean(tri, axis=0)
    centroids.append(centroid)

centroids = np.array(centroids)
rcns = centroids[:,0]
hcns = centroids[:,1]
vcns = centroids[:,2]


# ----------------------------
# 逆投影到可见面片 (生成3D BPSI)
# ----------------------------
SBP = np.zeros(len(ns))
for i in range(len(ns)):
    col = int(np.clip(rcns[i], 0, sar_width-1))
    row = int(np.clip(hcns[i], 0, sar_height-1))
    SBP[i] = sar_img[row, col]

print(f"总面片: {len(F)}, 可见面片: {len(ns)}")
print("前10个可见面片质心 (rcns,hcns,vcns) 与 SBP:")
for i in range(min(10,len(ns))):
    print(rcns[i], hcns[i], vcns[i], SBP[i])
# ----------------------------
# 可见面片质心 + SBP 可视化
# ----------------------------
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')

# 使用 SBP 强度映射颜色
norm = plt.Normalize(SBP.min(), SBP.max())
colors = plt.cm.viridis(norm(SBP))

ax.scatter(rcns, hcns, vcns, c=colors, s=20)
ax.set_xlabel('r (X_radar)')
ax.set_ylabel('h (Y_radar)')
ax.set_zlabel('v (Z_radar)')
ax.set_title('3D BPSI Visualization (Visible Face Centroids)')

# 可选：添加色条
mappable = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
mappable.set_array([])
plt.colorbar(mappable, ax=ax, label='SAR Intensity (SBP)')

plt.show()

# ----------------------------
# STL + 3D BPSI 可视化
# ----------------------------
fig = plt.figure(figsize=(12,10))
ax = fig.add_subplot(111, projection='3d')

# 1️⃣ 绘制 STL 模型（所有面片，半透明）
all_triangles = V_radar[F].reshape(-1,3,3)
mesh_collection = Poly3DCollection(all_triangles, facecolor='lightgray', edgecolor='k', alpha=0.2)
ax.add_collection3d(mesh_collection)

# 2️⃣ 绘制可见面片，并根据 SBP 上色
visible_triangles = V_radar[F[ns]]  # 可见面片 N_visible x 3 x 3
# SBP 归一化到 [0,1] 作为 colormap
norm = plt.Normalize(SBP.min(), SBP.max())
colors = plt.cm.viridis(norm(SBP))

for i, tri in enumerate(visible_triangles):
    tri_collection = Poly3DCollection([tri], facecolor=colors[i], edgecolor='k', alpha=1.0)
    ax.add_collection3d(tri_collection)

# 3️⃣ 设置坐标范围
all_points = V_radar
ax.set_xlim(all_points[:,0].min(), all_points[:,0].max())
ax.set_ylim(all_points[:,1].min(), all_points[:,1].max())
ax.set_zlim(all_points[:,2].min(), all_points[:,2].max())

ax.set_xlabel('r (X_radar)')
ax.set_ylabel('h (Y_radar)')
ax.set_zlabel('v (Z_radar)')
ax.set_title('STL + 3D BPSI Visualization (Visible Face Intensity)')

# 4️⃣ 添加色条
mappable = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
mappable.set_array([])
plt.colorbar(mappable, ax=ax, label='SAR Intensity (SBP)')

plt.tight_layout()
plt.show()