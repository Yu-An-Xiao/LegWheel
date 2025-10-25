import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from matplotlib.patches import Circle
from matplotlib.patches import Wedge
from matplotlib.lines import Line2D
import time
import LegModel
from FittedCoefficient import *

# 設定全域字體為 Liberation Serif (Times New Roman 的替代品)
plt.rcParams['font.family'] = 'Liberation Serif'
plt.rcParams['font.size'] = 12
plt.rcParams['xtick.labelsize'] =22  # x軸刻度字體大小
plt.rcParams['ytick.labelsize'] = 22  # y軸刻度字體大小

class PlotLeg(LegModel.LegModel):
    def __init__(self, sim=True):
        super().__init__(sim=sim)
        self.forward(np.deg2rad(17), 0, vector=False)
        self.O = np.array([0, 0])   # origin of leg in world coordinate
        self.leg_shape = self.LegShape(self, self.O)   # initial pose of leg
        
    ## Shape Of Leg ##  
    class LegShape:
        def __init__(self, leg_model, O):
            self.O = O
            self.leg_model = leg_model
            self.R = leg_model.R
            self.r = leg_model.r
            self.radius = leg_model.radius
            # Plot setting 
            self.fig_size = 10
            self.mark_size = 2.0
            self.line_width = 1.0
            self.zorder = 1.0
            self.color = "black"
            self.link_alpha = 0.0
            self.get_shape(O)
            
        class rim:
            def __init__(self, arc, arc_out, start, arc_fill):
                self.arc = [arc, arc_out]   # inner & outer arcs
                self.start = start          # start angle 
                self.arc_fill = arc_fill    # fill white between inner & outer arcs
                
        def get_shape(self, O):
            self.O = np.array(O)    # origin of leg in world coordinate
            # four rims (inner arc, outer arc, start angle) with different colors
            self.upper_rim_r = self.rim( *self.get_arc(self.leg_model.F_r, self.leg_model.H_r, self.leg_model.U_r, self.r, color='red'))
            self.upper_rim_l = self.rim( *self.get_arc(self.leg_model.H_l, self.leg_model.F_l, self.leg_model.U_l, self.r, color='green'))
            self.lower_rim_r = self.rim( *self.get_arc(self.leg_model.G,   self.leg_model.F_r, self.leg_model.L_r, self.r, color='blue'))
            self.lower_rim_l = self.rim( *self.get_arc(self.leg_model.F_l, self.leg_model.G,   self.leg_model.L_l, self.r, color='orange'))
            # five joints on the rims   (center, radius)
            self.upper_joint_r = self.get_circle(self.leg_model.H_r, self.r) 
            self.upper_joint_l = self.get_circle(self.leg_model.H_l, self.r) 
            self.lower_joint_r = self.get_circle(self.leg_model.F_r, self.r) 
            self.lower_joint_l = self.get_circle(self.leg_model.F_l, self.r) 
            self.G_joint       = self.get_circle(self.leg_model.G,   self.r)
            # six bars  (point1, point2)
            self.OB_bar_r = self.get_line(0, self.leg_model.B_r) 
            self.OB_bar_l = self.get_line(0, self.leg_model.B_l) 
            self.AE_bar_r = self.get_line(self.leg_model.A_r, self.leg_model.E)
            self.AE_bar_l = self.get_line(self.leg_model.A_l, self.leg_model.E)
            self.CD_bar_r = self.get_line(self.leg_model.C_r, self.leg_model.D_r)
            self.CD_bar_l = self.get_line(self.leg_model.C_l, self.leg_model.D_l) 
            
        def get_arc(self, p1, p2, o, offset=0.01, color=None):
            if color is None:
                color = self.color
            start = np.angle(p1-o, deg=True)
            end = np.angle(p2-o, deg=True)
            radius = np.abs(p1-o)
            arc = Arc(self.O+[o.real, o.imag], 2*(radius-offset), 2*(radius-offset), angle=0.0, theta1=start, theta2=end, color=color, linewidth=self.line_width, zorder=self.zorder)
            arc_out = Arc(self.O+[o.real, o.imag], 2*(radius+offset), 2*(radius+offset), angle=0.0, theta1=start, theta2=end, color=color, linewidth=self.line_width, zorder=self.zorder)
            arc_fill = Wedge(center=self.O+[o.real, o.imag], r=(radius+offset), width=2*offset, theta1=start, theta2=end, facecolor=(1, 1, 1, self.link_alpha), zorder=self.zorder-0.00001)
            return arc, arc_out, start, arc_fill

        def get_circle(self, o, r):
            circle = Circle(self.O+[o.real, o.imag], radius=r, facecolor=(1, 1, 1, self.link_alpha), edgecolor=self.color, linewidth=self.line_width, zorder=self.zorder)
            # circle = Arc([o.real, o.imag], 2*r, 2*r, angle=0.0, theta1=0, theta2=360, color=self.color, linewidth=self.line_width, zorder=self.zorder)
            return circle

        def get_line(self, p1, p2):
            line = Line2D(self.O[0]+[p1.real, p2.real], self.O[1]+[p1.imag, p2.imag], marker='o', markersize=self.mark_size, linestyle='-', color=self.color, linewidth=self.line_width, zorder=self.zorder)
            return line
        
        
    ## Parameters Setting ##
    def setting(self, fig_size=-1, mark_size=-1, line_width=-1, link_alpha=-1, color=None, zorder=None):
        if fig_size != -1:
            self.leg_shape.fig_size = fig_size
        if mark_size != -1:
            self.leg_shape.mark_size = mark_size
        if line_width != -1:
            self.leg_shape.line_width = line_width
        if link_alpha != -1:
            self.leg_shape.link_alpha = link_alpha
        if color != None:
            self.leg_shape.color = color
        if zorder != None:
            self.leg_shape.zorder = zorder

            
    #### Plot leg with current shape ####
    def plot_leg(self, theta, beta, O, ax):
        # Initialize all graphics 
        self.forward(theta, beta, vector=False)  # update to apply displacement of origin of leg.
        self.leg_shape.get_shape(O)
        # self.center_line, = ax.plot([], [], linestyle='--', color='blue', linewidth=1)   # center line (Axis of Symmetry)
        # Add leg part to the plot
        for key, value in self.leg_shape.__dict__.items():
            if "rim" in key:
                ax.add_patch(value.arc[0])
                ax.add_patch(value.arc[1])
                if self.leg_shape.link_alpha > 0:
                    ax.add_patch(value.arc_fill)
            elif "joint" in key:
                ax.add_patch(value)
            elif "bar" in key:
                ax.add_line(value)
        # Joint points
        self.joint_points = [ ax.plot([], [], marker='o', color=self.leg_shape.color, markersize=self.leg_shape.mark_size, zorder=self.leg_shape.zorder+0.00001)[0] for _ in range(5) ]   # five dots at the center of joints
        for i, circle in enumerate([self.leg_shape.upper_joint_r, self.leg_shape.upper_joint_l, self.leg_shape.lower_joint_r, self.leg_shape.lower_joint_l, self.leg_shape.G_joint]):
            center = circle.get_center()
            self.joint_points[i].set_data([center[0]], [center[1]])
        
        # Rim centers (輪框圓心)
        self.rim_centers = []
        rim_center_data = [
            (self.U_r, 'U_r', 'red'),    # 右上輪框圓心
            (self.U_l, 'U_l', 'green'),    # 左上輪框圓心  
            (self.L_r, 'L_r', 'blue'),   # 右下輪框圓心
            (self.L_l, 'L_l', 'orange'),   # 左下輪框圓心
            # (self.G, 'G', 'green')       # 中心點
        ]
        
        for center_pos, label, color in rim_center_data:
            # 標記輪框圓心
            center_x = O[0] + center_pos.real
            center_y = O[1] + center_pos.imag
            
            # 繪製圓心點
            center_point = ax.plot(center_x, center_y, 'o', color=color, markersize=4, 
                                 markeredgewidth=3, zorder=self.leg_shape.zorder+0.0001)[0]
            self.rim_centers.append(center_point)
            
            # # 添加標籤
            # ax.annotate(f'{label} center', 
            #            xy=(center_x, center_y), 
            #            xytext=(10, 10), 
            #            textcoords='offset points',
            #            fontsize=8, 
            #            color=color,
            #            fontweight='bold',
            #            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
        
        # 添加特定點之間的虛線連接
        dashed_connections = [
            # (起點, 終點, 顏色, 標籤)
            (self.U_r, self.H_r, 'red', 'U_r-H_r'),
            (self.U_r, self.F_r, 'red', 'U_r-F_r'),
            (self.U_l, self.H_l, 'green', 'U_l-H_l'),
            (self.U_l, self.F_l, 'green', 'U_l-F_l'),
            (self.L_r, self.G, 'blue', 'L_r-G'),
            (self.L_r, self.F_r, 'blue', 'L_r-F_r'),
            (self.L_l, self.F_l, 'orange', 'L_l-F_l'),
            (self.L_l, self.G, 'orange', 'L_l-G'),
            # 添加 G、E、O 點之間的連線
            (self.G, self.E, 'purple', 'G-E'),
            (self.E, 0, 'purple', 'E-O'),  # 0 表示原點 O
            (self.G, 0, 'purple', 'G-O'),  # G 到原點 O 的連線
        ]
        
        for start_point, end_point, line_color, line_label in dashed_connections:
            # 計算起點和終點的實際座標
            if start_point == 0:  # 起點是原點
                start_x = O[0]
                start_y = O[1]
            else:
                start_x = O[0] + start_point.real
                start_y = O[1] + start_point.imag
                
            if end_point == 0:  # 終點是原點
                end_x = O[0]
                end_y = O[1]
            else:
                end_x = O[0] + end_point.real
                end_y = O[1] + end_point.imag
            
            # 檢查是否為 G-E-O 相關的連線
            is_geo_line = line_label in ['G-E', 'E-O', 'G-O']
            
            if is_geo_line:
                # 只對 G-E-O 連線進行延長
                start_extension_ratio = 0.15  # 起點延長15%
                end_extension_ratio = 0.45    # 終點延長45%
                
                # 計算方向向量
                dx = end_x - start_x
                dy = end_y - start_y
                length = np.sqrt(dx**2 + dy**2)
                
                if length > 0:  # 避免除零錯誤
                    # 單位方向向量
                    unit_dx = dx / length
                    unit_dy = dy / length
                    
                    # 分別計算起點和終點的延長距離
                    start_extension_length = length * start_extension_ratio
                    end_extension_length = length * end_extension_ratio
                    
                    # 計算延長後的起點和終點
                    extended_start_x = start_x - unit_dx * start_extension_length
                    extended_start_y = start_y - unit_dy * start_extension_length
                    extended_end_x = end_x + unit_dx * end_extension_length
                    extended_end_y = end_y + unit_dy * end_extension_length
                    
                    # 繪製延長的虛線
                    ax.plot([extended_start_x, extended_end_x], [extended_start_y, extended_end_y], 
                           linestyle='--', color=line_color, linewidth=1.5, 
                           alpha=0.7, zorder=self.leg_shape.zorder-0.1,
                           label=line_label)
                else:
                    # 如果長度為0，繪製原始線段
                    ax.plot([start_x, end_x], [start_y, end_y], 
                           linestyle='--', color=line_color, linewidth=1.5, 
                           alpha=0.7, zorder=self.leg_shape.zorder-0.1,
                           label=line_label)
            else:
                # 其他連線不延長，繪製原始線段
                ax.plot([start_x, end_x], [start_y, end_y], 
                       linestyle='--', color=line_color, linewidth=1.5, 
                       alpha=0.7, zorder=self.leg_shape.zorder-0.1,
                       label=line_label)
        
        # 添加 xy 軸，原點為 (0,0)，範圍為正負 0.2m
        axis_range = 0.2
        
        # 繪製 x 軸箭頭
        ax.annotate('', xy=(axis_range, 0), xytext=(-axis_range, 0),
                   arrowprops=dict(arrowstyle='->', color='gray', lw=2, alpha=0.8))
        # 繪製 y 軸箭頭  
        ax.annotate('', xy=(0, axis_range), xytext=(0, -axis_range),
                   arrowprops=dict(arrowstyle='->', color='gray', lw=2, alpha=0.8))
        
        # # 添加軸標籤
        # ax.text(axis_range-0.01, -0.02, 'X', fontsize=12, fontweight='bold', ha='right', va='top', family='Liberation Serif')
        # ax.text(0.01, axis_range-0.01, 'Y', fontsize=12, fontweight='bold', ha='left', va='bottom', family='Liberation Serif')
        
        # 在原點標記 (0,0)
        ax.plot(0, 0, 'ko', markersize=8, markerfacecolor='black', markeredgecolor='white', 
                markeredgewidth=2, zorder=self.leg_shape.zorder+0.001)
        
        # 設定軸的範圍
        ax.set_xlim(-axis_range, axis_range)
        ax.set_ylim(-axis_range, axis_range)
        
        # 設定刻度間距為0.1m
        import matplotlib.ticker as ticker
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.05))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
            
        return ax  
    
    #### Plot leg on one fig given from user ####
    def plot_by_angle(self, theta=np.deg2rad(17.0), beta=0, O=np.array([0, 0]), ax=None): 
        O = np.array(O)
        if ax is None:
            fig, ax = plt.subplots()
        # Plot setting
        ax.set_aspect('equal')  # 座標比例相同
        ax = self.plot_leg(theta, beta, O, ax)
        return ax

    #### Plot leg by given foothold of G, lower rim, or upper rim ####
    def plot_by_rim(self, foothold=np.array([0, 0]), O=np.array([0, 0]), rim='G', ax=None): 
        O = np.array(O)
        foothold = np.array(foothold)
        if rim == 'G':
            theta, beta = self.inverse(foothold - O + np.array([0, self.r]), 'G')
        elif rim == 'lower':
            if foothold[0] > O[0]:  # left lower rim
                theta, beta = self.inverse(foothold - O + np.array([0, self.radius]), 'L_l')
            else:                   # right lower rim
                theta, beta = self.inverse(foothold - O + np.array([0, self.radius]), 'L_r')
        elif rim == 'upper':
            if foothold[0] > O[0]:  # left lower rim
                theta, beta = self.inverse(foothold - O + np.array([0, self.radius]), 'U_l')
            else:                   # right lower rim
                theta, beta = self.inverse(foothold - O + np.array([0, self.radius]), 'U_r')
            
        if ax is None:
            fig, ax = plt.subplots()
        # plot setting
        ax.set_aspect('equal')  # 座標比例相同
        ax = self.plot_leg(theta, beta, O, ax)
        return ax
    

if __name__ == '__main__':
    file_name = 'plot_leg_example'
    start_time = time.time()  # end time
    
    plot_leg = PlotLeg()  # rad
    
    # 繪製腿部結構並標示輪框圓心
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 使用不同角度來顯示輪框圓心
    ax = plot_leg.plot_by_angle(np.deg2rad(50), np.deg2rad(30), [0., 0.], ax=ax)

    # 設置圖形屬性
    ax.grid(True, alpha=0.3)
    # ax.set_title(r'Definition of Contact Angle $\alpha$', fontsize=18, fontweight='bold', family='Liberation Serif')
    ax.set_xlabel('X (m)', fontsize=22, family='Liberation Serif')
    ax.set_ylabel('Y (m)', fontsize=22, family='Liberation Serif')
    
    # 輸出輪框圓心位置信息
    print("=" * 50)
    print("輪框圓心位置:")
    print("=" * 50)
    print(f"右上輪框 (U_r): ({plot_leg.U_r.real:.6f}, {plot_leg.U_r.imag:.6f})")
    print(f"左上輪框 (U_l): ({plot_leg.U_l.real:.6f}, {plot_leg.U_l.imag:.6f})")
    print(f"右下輪框 (L_r): ({plot_leg.L_r.real:.6f}, {plot_leg.L_r.imag:.6f})")
    print(f"左下輪框 (L_l): ({plot_leg.L_l.real:.6f}, {plot_leg.L_l.imag:.6f})")
    print(f"中心點 (G): ({plot_leg.G.real:.6f}, {plot_leg.G.imag:.6f})")
    print("=" * 50)
    
    # plt.savefig(file_name + '.png')
    
    end_time = time.time()  # end time
    print(f"\nExecution Time: {end_time - start_time:.4f} seconds")
    
    plt.show()
    plt.close()