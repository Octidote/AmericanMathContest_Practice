# constraints_visualization.py

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ConstraintsVisualizer:
    """约束条件可视化器"""

    def __init__(self, params=None):
        """初始化，可以传入参数"""
        if params:
            # 使用传入的参数
            self.N0 = params.get('N0', 1.67e6)
            self.tau = params.get('tau', 12)
            self.investment_ratio = params.get('investment_ratio', 0.18)
            self.max_visitors = params.get('max_visitors', 2.2e6)
            self.min_visitors = params.get('min_visitors', 1.2e6)
            self.max_emissions = params.get('max_emissions', 4.0e4)
            self.max_investment = params.get('max_investment', 25)
        else:
            # 使用默认参数
            self.N0 = 1.67e6
            self.tau = 12
            self.investment_ratio = 0.18
            self.max_visitors = 2.2e6
            self.min_visitors = 1.2e6
            self.max_emissions = 4.0e4
            self.max_investment = 25

        print(f"约束可视化器初始化完成，使用参数:")
        print(f"基准游客数: {self.N0:,.0f}")
        print(f"生态税率: ${self.tau}")
        print(f"投资比例: {self.investment_ratio * 100:.0f}%")

    def create_constraints_3d(self, show=True):
        """创建约束条件的3D可视化"""
        fig = plt.figure(figsize=(20, 12))

        # 1. 预算约束
        ax1 = fig.add_subplot(231, projection='3d')
        self._plot_budget_constraint(ax1)

        # 2. 游客容量约束
        ax2 = fig.add_subplot(232, projection='3d')
        self._plot_visitor_constraint(ax2)

        # 3. 排放约束
        ax3 = fig.add_subplot(233, projection='3d')
        self._plot_emission_constraint(ax3)

        # 4. 投资范围约束
        ax4 = fig.add_subplot(234, projection='3d')
        self._plot_investment_range(ax4)

        # 5. 综合约束可行域
        ax5 = fig.add_subplot(235, projection='3d')
        self._plot_feasible_region(ax5)

        # 6. 约束关系图
        ax6 = fig.add_subplot(236)
        self._plot_constraint_relationships(ax6)

        plt.suptitle('约束条件3D可视化', fontsize=16, fontweight='bold', y=0.95)
        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def _plot_budget_constraint(self, ax):
        """绘制预算约束"""
        # 生成网格
        C_env = np.linspace(0, 20, 20)
        C_inv = np.linspace(0, 20, 20)
        C_env_grid, C_inv_grid = np.meshgrid(C_env, C_inv)

        # 计算最大游客数对应的预算
        max_budget = self.tau * self.max_visitors * self.investment_ratio / 1e6
        C_com_grid = max_budget - C_env_grid - C_inv_grid

        # 绘制预算平面
        surf = ax.plot_surface(C_env_grid, C_inv_grid, C_com_grid,
                               alpha=0.5, color='blue', label='预算上限')

        # 标记可行区域
        mask = C_com_grid >= 0
        C_com_feasible = np.where(mask, C_com_grid, np.nan)

        ax.plot_surface(C_env_grid, C_inv_grid, C_com_feasible,
                        alpha=0.3, color='green', label='可行域')

        ax.set_xlabel('环境投资')
        ax.set_ylabel('基础设施')
        ax.set_zlabel('社区投资')
        ax.set_title('预算约束: C_env + C_inv + C_com ≤ 预算', fontsize=11)
        ax.legend()

    def _plot_visitor_constraint(self, ax):
        """绘制游客容量约束"""
        C_env = np.linspace(0, 20, 20)
        C_inv = np.linspace(0, 20, 20)
        C_env_grid, C_inv_grid = np.meshgrid(C_env, C_inv)

        # 计算游客数
        N_grid = np.minimum(self.N0 * (1 + 0.06 * np.sqrt(C_env_grid)), self.max_visitors)

        # 标记可行区域
        feasible_mask = (N_grid >= self.min_visitors) & (N_grid <= self.max_visitors)
        N_feasible = np.where(feasible_mask, N_grid, np.nan)

        # 绘制表面
        surf1 = ax.plot_surface(C_env_grid, C_inv_grid, N_grid / 1e6,
                                alpha=0.5, color='orange', label='游客容量')

        surf2 = ax.plot_surface(C_env_grid, C_inv_grid, N_feasible / 1e6,
                                alpha=0.8, color='green', label='可行域')

        ax.set_xlabel('环境投资')
        ax.set_ylabel('基础设施')
        ax.set_zlabel('游客数 (百万)')
        ax.set_title('游客约束: 1.2M ≤ 游客 ≤ 2.2M', fontsize=11)
        ax.legend()

    def _plot_emission_constraint(self, ax):
        """绘制排放约束"""
        C_env = np.linspace(0, 20, 20)
        N = np.linspace(self.min_visitors, self.max_visitors, 20)
        C_env_grid, N_grid = np.meshgrid(C_env, N)

        # 计算排放量
        E_grid = 0.018 * N_grid * np.exp(-0.08 * C_env_grid)

        # 标记可行区域
        feasible_mask = E_grid <= self.max_emissions
        E_feasible = np.where(feasible_mask, E_grid, np.nan)

        # 绘制表面
        surf1 = ax.plot_surface(C_env_grid, N_grid / 1e6, E_grid / 1e3,
                                alpha=0.5, color='red', label='碳排放')

        surf2 = ax.plot_surface(C_env_grid, N_grid / 1e6, E_feasible / 1e3,
                                alpha=0.8, color='green', label='可行域')

        ax.set_xlabel('环境投资')
        ax.set_ylabel('游客数 (百万)')
        ax.set_zlabel('排放 (千吨)')
        ax.set_title('排放约束: E ≤ 40kt', fontsize=11)
        ax.legend()

    def _plot_investment_range(self, ax):
        """绘制投资范围约束"""
        # 创建立方体表示投资范围
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        # 定义立方体顶点
        vertices = np.array([
            [0, 0, 0],
            [self.max_investment, 0, 0],
            [self.max_investment, self.max_investment, 0],
            [0, self.max_investment, 0],
            [0, 0, self.max_investment],
            [self.max_investment, 0, self.max_investment],
            [self.max_investment, self.max_investment, self.max_investment],
            [0, self.max_investment, self.max_investment]
        ])

        # 定义立方体面
        faces = [
            [vertices[0], vertices[1], vertices[2], vertices[3]],  # 底面
            [vertices[4], vertices[5], vertices[6], vertices[7]],  # 顶面
            [vertices[0], vertices[1], vertices[5], vertices[4]],  # 前面
            [vertices[2], vertices[3], vertices[7], vertices[6]],  # 后面
            [vertices[1], vertices[2], vertices[6], vertices[5]],  # 右面
            [vertices[0], vertices[3], vertices[7], vertices[4]]  # 左面
        ]

        # 绘制立方体
        cube = Poly3DCollection(faces, alpha=0.1, color='blue', label='投资范围')
        ax.add_collection3d(cube)

        # 标记最小投资区域
        min_vertices = np.array([
            [1, 1, 1],
            [self.max_investment, 1, 1],
            [self.max_investment, self.max_investment, 1],
            [1, self.max_investment, 1],
            [1, 1, self.max_investment],
            [self.max_investment, 1, self.max_investment],
            [self.max_investment, self.max_investment, self.max_investment],
            [1, self.max_investment, self.max_investment]
        ])

        min_faces = [
            [min_vertices[0], min_vertices[1], min_vertices[2], min_vertices[3]],
            [min_vertices[4], min_vertices[5], min_vertices[6], min_vertices[7]]
        ]

        feasible_cube = Poly3DCollection(min_faces, alpha=0.3, color='green', label='可行域')
        ax.add_collection3d(feasible_cube)

        ax.set_xlabel('环境投资')
        ax.set_ylabel('基础设施')
        ax.set_zlabel('社区投资')
        ax.set_title('投资范围: 1 ≤ 各项投资 ≤ 25', fontsize=11)
        ax.legend()
        ax.set_xlim(0, self.max_investment)
        ax.set_ylim(0, self.max_investment)
        ax.set_zlim(0, self.max_investment)

    def _plot_feasible_region(self, ax):
        """绘制综合约束可行域"""
        # 生成随机点
        np.random.seed(42)
        n_points = 1000

        # 随机生成投资组合
        C_env = np.random.uniform(0, 25, n_points)
        C_inv = np.random.uniform(0, 25, n_points)
        C_com = np.random.uniform(0, 25, n_points)

        # 检查每个点是否满足所有约束
        feasible = []
        infeasible = []

        for i in range(n_points):
            # 计算游客数
            N = min(self.N0 * (1 + 0.06 * np.sqrt(C_env[i])), self.max_visitors)

            # 计算排放
            E = 0.018 * N * np.exp(-0.08 * C_env[i])

            # 计算预算
            budget = self.tau * N * self.investment_ratio / 1e6

            # 检查约束
            is_feasible = (
                    N >= self.min_visitors and
                    N <= self.max_visitors and
                    E <= self.max_emissions and
                    C_env[i] + C_inv[i] + C_com[i] <= budget and
                    C_env[i] >= 1 and C_env[i] <= 25 and
                    C_inv[i] >= 1 and C_inv[i] <= 25 and
                    C_com[i] >= 1 and C_com[i] <= 25
            )

            if is_feasible:
                feasible.append((C_env[i], C_inv[i], C_com[i]))
            else:
                infeasible.append((C_env[i], C_inv[i], C_com[i]))

        # 绘制点
        if feasible:
            feasible = np.array(feasible)
            ax.scatter(feasible[:, 0], feasible[:, 1], feasible[:, 2],
                       color='green', alpha=0.6, s=10, label='可行点')

        if infeasible:
            infeasible = np.array(infeasible)
            ax.scatter(infeasible[:, 0], infeasible[:, 1], infeasible[:, 2],
                       color='red', alpha=0.1, s=5, label='不可行点')

        ax.set_xlabel('环境投资')
        ax.set_ylabel('基础设施')
        ax.set_zlabel('社区投资')
        ax.set_title('综合约束可行域', fontsize=11)
        ax.legend()

    def _plot_constraint_relationships(self, ax):
        """绘制约束关系图"""
        constraints = [
            '预算约束\n投资 ≤ 税收×投资比例',
            '游客下限\n游客 ≥ 120万人',
            '游客上限\n游客 ≤ 220万人',
            '排放约束\n排放 ≤ 40千吨',
            '投资下限\n各项投资 ≥ 1百万',
            '投资上限\n各项投资 ≤ 25百万'
        ]

        # 创建约束网络图
        n_constraints = len(constraints)

        # 计算连接强度（基于约束之间的关系）
        connections = np.zeros((n_constraints, n_constraints))

        # 预算约束影响所有投资约束
        connections[0, 4] = 1.0
        connections[0, 5] = 0.8

        # 游客约束影响排放约束
        connections[1, 3] = 0.7
        connections[2, 3] = 0.7

        # 投资约束影响游客约束
        connections[4, 1] = 0.6
        connections[4, 2] = 0.6
        connections[5, 1] = 0.5
        connections[5, 2] = 0.5

        # 绘制网络图
        pos = {}
        for i, constraint in enumerate(constraints):
            angle = 2 * np.pi * i / n_constraints
            radius = 1.5
            pos[i] = (radius * np.cos(angle), radius * np.sin(angle))

            # 绘制节点
            ax.scatter(pos[i][0], pos[i][1], s=300, color='lightblue',
                       edgecolor='black', linewidth=2, zorder=2)

            # 添加标签
            ax.text(pos[i][0], pos[i][1], constraint, ha='center',
                    va='center', fontsize=8, fontweight='bold')

        # 绘制连接线
        for i in range(n_constraints):
            for j in range(n_constraints):
                if connections[i, j] > 0:
                    # 计算箭头位置
                    x1, y1 = pos[i]
                    x2, y2 = pos[j]

                    # 绘制箭头
                    dx, dy = x2 - x1, y2 - y1
                    length = np.sqrt(dx * dx + dy * dy)

                    if length > 0.1:  # 避免自连接
                        # 缩短箭头避免重叠
                        shorten = 0.85
                        x2 = x1 + dx * shorten
                        y2 = y1 + dy * shorten

                        # 绘制线
                        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                                    arrowprops=dict(arrowstyle='->',
                                                    color='red',
                                                    alpha=connections[i, j],
                                                    linewidth=connections[i, j] * 2))

        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title('约束条件关系网络', fontsize=11, fontweight='bold')

    def create_constraint_sankey(self, show=True):
        """创建约束的桑基图（展示约束间的关系）"""
        fig, ax = plt.subplots(figsize=(12, 8))

        # 约束类型和权重
        constraint_types = ['预算约束', '容量约束', '环境约束', '投资约束']
        weights = [30, 25, 25, 20]  # 重要性权重

        # 创建桑基图样式的流程图
        ax.axis('off')

        # 绘制左侧的约束类型
        left_positions = np.linspace(0.1, 0.9, len(constraint_types))

        for i, (ctype, weight, pos) in enumerate(zip(constraint_types, weights, left_positions)):
            # 绘制矩形
            rect = plt.Rectangle((0.1, pos - 0.05), 0.1, 0.1,
                                 facecolor=plt.cm.Set3(i / len(constraint_types)),
                                 edgecolor='black', alpha=0.8)
            ax.add_patch(rect)

            # 添加标签
            ax.text(0.15, pos, f'{ctype}\n权重: {weight}%',
                    ha='center', va='center', fontsize=9, fontweight='bold')

        # 绘制右侧的影响指标
        impact_areas = ['经济收益', '环境质量', '居民满意', '游客体验']
        impact_weights = [35, 25, 20, 20]
        right_positions = np.linspace(0.1, 0.9, len(impact_areas))

        for i, (area, weight, pos) in enumerate(zip(impact_areas, impact_weights, right_positions)):
            # 绘制矩形
            rect = plt.Rectangle((0.8, pos - 0.05), 0.1, 0.1,
                                 facecolor=plt.cm.Set3((i + 4) / 8),
                                 edgecolor='black', alpha=0.8)
            ax.add_patch(rect)

            # 添加标签
            ax.text(0.85, pos, f'{area}\n影响: {weight}%',
                    ha='center', va='center', fontsize=9, fontweight='bold')

        # 绘制连接线（模拟桑基图）
        connections = [
            (0, 0, 0.8),  # 预算约束 -> 经济收益
            (0, 1, 0.2),  # 预算约束 -> 环境质量
            (1, 2, 0.6),  # 容量约束 -> 居民满意
            (1, 3, 0.4),  # 容量约束 -> 游客体验
            (2, 1, 0.7),  # 环境约束 -> 环境质量
            (2, 2, 0.3),  # 环境约束 -> 居民满意
            (3, 0, 0.5),  # 投资约束 -> 经济收益
            (3, 3, 0.5),  # 投资约束 -> 游客体验
        ]

        for left_idx, right_idx, width in connections:
            # 贝塞尔曲线连接
            left_x, left_y = 0.2, left_positions[left_idx]
            right_x, right_y = 0.8, right_positions[right_idx]

            # 控制点
            cp1_x, cp1_y = 0.4, left_y
            cp2_x, cp2_y = 0.6, right_y

            # 绘制贝塞尔曲线
            from matplotlib.path import Path
            import matplotlib.patches as patches

            verts = [(left_x, left_y),
                     (cp1_x, cp1_y),
                     (cp2_x, cp2_y),
                     (right_x, right_y)]

            codes = [Path.MOVETO,
                     Path.CURVE4,
                     Path.CURVE4,
                     Path.CURVE4]

            path = Path(verts, codes)
            patch = patches.PathPatch(path, facecolor='none',
                                      edgecolor='gray', alpha=width,
                                      linewidth=width * 5)
            ax.add_patch(patch)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title('约束条件与影响指标的关联图', fontsize=14, fontweight='bold')

        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def run_all_visualizations(self):
        """运行所有可视化"""
        print("1. 生成3D约束可视化...")
        self.create_constraints_3d()

        print("2. 生成约束关系图...")
        self.create_constraint_sankey()

        print("\n✓ 所有约束可视化完成!")


def main():
    """主函数 - 独立运行"""
    print("约束条件可视化分析")
    print("=" * 60)

    visualizer = ConstraintsVisualizer()
    visualizer.run_all_visualizations()

    print("=" * 60)


if __name__ == "__main__":
    main()