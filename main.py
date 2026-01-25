# sustainable_tourism_optimizer_fixed.py

import numpy as np
import math
from scipy.optimize import minimize, Bounds
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

# 解决中文字体问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置默认字体配置
matplotlib.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12
})


class SustainableTourismOptimizer:
    """可持续旅游模型优化器 - 修复版本"""

    def __init__(self):
        # 模型参数初始化
        self.E_max = 3.87e4  # 碳排放上限 (吨/年)
        self.b1 = 0.02  # 吨/人
        self.b2 = 3000  # 吨
        self.gamma = 0.001  # 投资效率衰减系数
        self.theta = 500  # 人/百万美元
        self.I0 = 0.84  # 基准压力指数

        # 居民满意度参数
        self.S0 = 100
        self.N0 = 1.67e6
        self.lambda1 = 25
        self.lambda2 = 0.72

        # 经济参数
        self.tau = 10  # 生态税率 (美元/人)
        self.p = 191.6  # 人均消费 (美元/人)

        # 权重系数
        self.alpha1 = 0.40
        self.alpha2 = 0.20
        self.alpha3 = 0.20
        self.alpha4 = 0.20

        # 基准值
        self.R0 = 3.75e8
        self.E0 = 38700
        self.I0_ref = 2.0
        self.S0_ref = 80

        # 投资约束
        self.investment_ratio = 0.15
        self.theta_corr = 10

        # 添加颜色配置
        self.colors = {
            'env': '#2E8B57',  # 环境绿
            'infra': '#4169E1',  # 基础设施蓝
            'community': '#FF8C00',  # 社区橙
            'optimal': '#FF4500',  # 最优解红
            'baseline': '#808080',  # 基准灰
            'surface': '#87CEEB',  # 表面蓝
            'grid': '#D3D3D3'  # 网格灰
        }

    def calculate_visitor_capacity(self, C_env):
        """计算环境承载力"""
        term = 1 - math.exp(-self.gamma * C_env)
        T_env = (self.E_max - self.b2 * term) / self.b1
        return max(1000, min(T_env, 2e6))

    def calculate_emissions(self, C_env, N):
        """计算碳排放"""
        N_clipped = min(N, 2e6)
        return max(0, self.b1 * N_clipped + self.b2 * (1 - math.exp(-self.gamma * C_env)))

    def calculate_infrastructure_pressure(self, C_inv, N):
        """计算基础设施压力"""
        N_clipped = min(N, 2e6)
        if C_inv < 0.1:
            C_inv = 0.1
        denominator = C_inv / self.theta_corr + self.I0
        return N_clipped / denominator / 1000

    def calculate_satisfaction(self, C_com, N):
        """计算居民满意度"""
        N_clipped = min(N, 2e6)
        satisfaction = self.S0 - self.lambda1 * (N_clipped / self.N0) + self.lambda2 * math.log(C_com + 1)
        return max(0, min(100, satisfaction))

    def calculate_revenue(self, N):
        """计算旅游收入"""
        N_clipped = min(N, 2e6)
        return (self.p + self.tau) * N_clipped / 1000

    def objective_function(self, x):
        """目标函数：最大化综合效益"""
        C_env, C_inv, C_com = x

        # 确保投资不为负
        C_env = max(0, C_env)
        C_inv = max(0, C_inv)
        C_com = max(0, C_com)

        # 计算游客容量
        N = self.calculate_visitor_capacity(C_env)

        # 计算总投资预算
        C_total = self.tau * N * self.investment_ratio / 1e6

        # 预算约束惩罚
        total_investment = C_env + C_inv + C_com
        budget_penalty = 0
        if total_investment > C_total * 1.1:
            budget_penalty = 1e3 * (total_investment - C_total) ** 2

        # 计算各项指标
        R = self.calculate_revenue(N)
        E = self.calculate_emissions(C_env, N)
        I = self.calculate_infrastructure_pressure(C_inv, N)
        S = self.calculate_satisfaction(C_com, N)

        # 归一化
        R_norm = R / max(self.R0 / 1000, 1)
        E_norm = E / max(self.E0, 1)
        I_norm = I / max(self.I0_ref, 0.1)
        S_norm = S / max(self.S0_ref, 1)

        # 综合效益
        benefit = (self.alpha1 * R_norm - self.alpha2 * E_norm -
                   self.alpha3 * I_norm + self.alpha4 * S_norm)

        return -benefit + budget_penalty

    def optimize(self):
        """执行优化"""
        x0 = [5, 5, 5]
        bounds = Bounds([0, 0, 0], [20, 20, 20])

        result = minimize(self.objective_function, x0,
                          method='SLSQP',
                          bounds=bounds,
                          options={'maxiter': 500, 'ftol': 1e-6, 'disp': False})

        return result

    def analyze_solution(self, result):
        """分析优化结果"""
        if not result.success:
            print(f"Optimization warning: {result.message}")

        C_env_opt, C_inv_opt, C_com_opt = result.x

        # 确保非负
        C_env_opt = max(0, C_env_opt)
        C_inv_opt = max(0, C_inv_opt)
        C_com_opt = max(0, C_com_opt)

        # 计算优化后指标
        N_opt = self.calculate_visitor_capacity(C_env_opt)
        total_investment = C_env_opt + C_inv_opt + C_com_opt
        C_total = self.tau * N_opt * self.investment_ratio / 1e6

        R_opt = self.calculate_revenue(N_opt)
        E_opt = self.calculate_emissions(C_env_opt, N_opt)
        I_opt = self.calculate_infrastructure_pressure(C_inv_opt, N_opt)
        S_opt = self.calculate_satisfaction(C_com_opt, N_opt)

        # 计算综合效益
        R_norm = R_opt / max(self.R0 / 1000, 1)
        E_norm = E_opt / max(self.E0, 1)
        I_norm = I_opt / max(self.I0_ref, 0.1)
        S_norm = S_opt / max(self.S0_ref, 1)
        benefit = (self.alpha1 * R_norm - self.alpha2 * E_norm -
                   self.alpha3 * I_norm + self.alpha4 * S_norm)

        # 基准情况
        C_env_base = 1.0
        C_inv_base = 1.0
        C_com_base = 1.0
        N_base = self.calculate_visitor_capacity(C_env_base)
        R_base = self.calculate_revenue(N_base)
        E_base = self.calculate_emissions(C_env_base, N_base)
        I_base = self.calculate_infrastructure_pressure(C_inv_base, N_base)
        S_base = self.calculate_satisfaction(C_com_base, N_base)

        # 计算改进百分比
        improvements = {
            'revenue': ((R_opt - R_base) / max(abs(R_base), 1)) * 100,
            'emissions': ((E_base - E_opt) / max(abs(E_base), 1)) * 100,
            'pressure': ((I_base - I_opt) / max(abs(I_base), 1)) * 100,
            'satisfaction': ((S_opt - S_base) / max(abs(S_base), 1)) * 100
        }

        return {
            'optimal_investment': {
                'C_env': C_env_opt,
                'C_inv': C_inv_opt,
                'C_com': C_com_opt,
                'C_total': total_investment,
                'budget_limit': C_total
            },
            'visitor_count': N_opt,
            'indicators': {
                'revenue': R_opt,
                'emissions': E_opt,
                'pressure': I_opt,
                'satisfaction': S_opt
            },
            'baseline': {
                'revenue': R_base,
                'emissions': E_base,
                'pressure': I_base,
                'satisfaction': S_base
            },
            'improvements': improvements,
            'optimization_success': result.success,
            'objective_value': -result.fun,
            'benefit_score': benefit
        }

    def create_interactive_3d_surface(self, analysis):
        """创建交互式3D曲面图（使用Plotly）"""
        # 生成网格数据
        C_env_range = np.linspace(0, 20, 30)
        C_inv_range = np.linspace(0, 20, 30)
        C_env_grid, C_inv_grid = np.meshgrid(C_env_range, C_inv_range)

        benefit_grid = np.zeros_like(C_env_grid)
        for i in range(len(C_env_range)):
            for j in range(len(C_inv_range)):
                C_env = C_env_range[i]
                C_inv = C_inv_range[j]
                C_com = max(0, 15 - C_env - C_inv)
                benefit_grid[j, i] = -self.objective_function([C_env, C_inv, C_com])

        # 创建Plotly图形
        fig = go.Figure(data=[
            go.Surface(
                z=benefit_grid,
                x=C_env_grid,
                y=C_inv_grid,
                colorscale='Viridis',
                opacity=0.8,
                name='Benefit Surface',
                contours={
                    "z": {"show": True, "usecolormap": True, "highlightcolor": "limegreen", "project": {"z": True}}
                }
            )
        ])

        # 添加最优解点
        C_env_opt = analysis['optimal_investment']['C_env']
        C_inv_opt = analysis['optimal_investment']['C_inv']
        C_com_opt = analysis['optimal_investment']['C_com']

        fig.add_trace(go.Scatter3d(
            x=[C_env_opt],
            y=[C_inv_opt],
            z=[analysis['objective_value']],
            mode='markers',
            marker=dict(
                size=10,
                color='red',
                symbol='diamond'
            ),
            name='Optimal Solution',
            text=f"Env: {C_env_opt:.2f}<br>Infra: {C_inv_opt:.2f}<br>Benefit: {analysis['objective_value']:.4f}",
            hoverinfo='text'
        ))

        # 更新布局
        fig.update_layout(
            title='Interactive 3D Benefit Surface',
            scene=dict(
                xaxis_title='Environmental Investment (million $)',
                yaxis_title='Infrastructure Investment (million $)',
                zaxis_title='Total Benefit Score',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            width=800,
            height=600,
            margin=dict(l=0, r=0, b=0, t=50)
        )

        return fig

    def create_cmax_3d_plot_fixed(self, analysis):
        """修复的C_max约束三维图"""
        fig = plt.figure(figsize=(14, 10))

        # 创建3D图
        ax = fig.add_subplot(111, projection='3d')

        # 获取最优解
        C_env_opt = analysis['optimal_investment']['C_env']
        C_inv_opt = analysis['optimal_investment']['C_inv']
        C_com_opt = analysis['optimal_investment']['C_com']
        C_total_opt = analysis['optimal_investment']['C_total']

        # 生成C_max平面
        C_max = min(25, max(C_total_opt * 1.5, 15))

        # 创建网格
        C_env_range = np.linspace(0, C_max, 30)
        C_inv_range = np.linspace(0, C_max, 30)
        C_env_grid, C_inv_grid = np.meshgrid(C_env_range, C_inv_range)

        # 计算C_com = C_max - C_env - C_inv
        C_com_grid = C_max - C_env_grid - C_inv_grid
        C_com_grid[C_com_grid < 0] = np.nan

        # 绘制平面 - 使用alpha控制透明度
        surface = ax.plot_surface(C_env_grid, C_inv_grid, C_com_grid,
                                  alpha=0.3, color=self.colors['surface'],
                                  edgecolor='gray', linewidth=0.3,
                                  label='Budget Constraint Plane')

        # 绘制边界线
        # 边界1: C_env从0到C_max, C_inv=0
        x1 = np.linspace(0, C_max, 50)
        y1 = np.zeros_like(x1)
        z1 = C_max - x1
        ax.plot(x1, y1, z1, color=self.colors['env'], linewidth=2.5, alpha=0.8)

        # 边界2: C_inv从0到C_max, C_env=0
        y2 = np.linspace(0, C_max, 50)
        x2 = np.zeros_like(y2)
        z2 = C_max - y2
        ax.plot(x2, y2, z2, color=self.colors['infra'], linewidth=2.5, alpha=0.8)

        # 边界3: C_com从0到C_max, C_env=C_max-C_com
        z3 = np.linspace(0, C_max, 50)
        x3 = C_max - z3
        y3 = np.zeros_like(z3)
        ax.plot(x3, y3, z3, color=self.colors['community'], linewidth=2.5, alpha=0.8)

        # 标记最优解点
        ax.scatter(C_env_opt, C_inv_opt, C_com_opt,
                   c=self.colors['optimal'], s=300, marker='*',
                   edgecolor='black', linewidth=1.5,
                   zorder=10, label='Optimal Solution')

        # 添加投影线（更细更浅）
        ax.plot([C_env_opt, C_env_opt], [C_inv_opt, C_inv_opt], [0, C_com_opt],
                'k:', alpha=0.3, linewidth=1)
        ax.plot([C_env_opt, C_env_opt], [0, C_inv_opt], [C_com_opt, C_com_opt],
                'k:', alpha=0.3, linewidth=1)
        ax.plot([0, C_env_opt], [C_inv_opt, C_inv_opt], [C_com_opt, C_com_opt],
                'k:', alpha=0.3, linewidth=1)

        # 添加坐标轴标签
        ax.set_xlabel('Environmental Investment\nC_env (million $)',
                      fontsize=11, labelpad=12, fontweight='bold')
        ax.set_ylabel('Infrastructure Investment\nC_inv (million $)',
                      fontsize=11, labelpad=12, fontweight='bold')
        ax.set_zlabel('Community Investment\nC_com (million $)',
                      fontsize=11, labelpad=12, fontweight='bold')

        # 设置坐标轴范围
        ax.set_xlim(0, C_max * 1.05)
        ax.set_ylim(0, C_max * 1.05)
        ax.set_zlim(0, C_max * 1.05)

        # 添加图例 - 放在图外
        ax.legend(loc='upper left', fontsize=10, bbox_to_anchor=(0, 0.95))

        # 添加标题
        ax.set_title('Budget Constraint Plane with Optimal Solution\n' +
                     f'C_max = ${C_max:.1f} million | ' +
                     f'Optimal: (${C_env_opt:.2f}, ${C_inv_opt:.2f}, ${C_com_opt:.2f})',
                     fontsize=13, fontweight='bold', pad=20)

        # 调整视角
        ax.view_init(elev=25, azim=45)

        plt.tight_layout()
        return fig

    def create_radar_chart(self, analysis):
        """创建改进的雷达图"""
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))

        # 指标数据
        categories = ['Revenue', 'Emissions\nReduction', 'Infrastructure\nPressure',
                      'Resident\nSatisfaction', 'Visitor\nCapacity']

        # 标准化数据
        improvements = analysis['improvements']
        values = [
            max(0, improvements['revenue']) / 10,  # 缩放因子
            max(0, improvements['emissions']),
            max(0, improvements['pressure']) * 2,
            max(0, improvements['satisfaction']),
            (analysis['visitor_count'] / self.N0) * 100  # 相对容量
        ]

        # 闭合数据
        values += values[:1]
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]

        # 绘制填充区域
        ax.fill(angles, values, color=self.colors['optimal'], alpha=0.25)
        ax.plot(angles, values, color=self.colors['optimal'], linewidth=2.5, marker='o')

        # 设置刻度标签
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11, fontweight='bold')

        # 添加数值标签
        for angle, value, category in zip(angles[:-1], values[:-1], categories):
            if value > 0:
                ax.text(angle, value + 2, f'{value:.1f}',
                        ha='center', va='center', fontsize=9, fontweight='bold')

        ax.set_ylim(0, max(values) * 1.3 if values else 50)
        ax.set_title('Performance Radar Chart\n(Normalized Indicators)',
                     fontsize=14, fontweight='bold', pad=20)

        plt.tight_layout()
        return fig

    def create_investment_allocation_chart(self, analysis):
        """创建投资分配图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 投资分配数据
        sizes = [analysis['optimal_investment'][k] for k in ['C_env', 'C_inv', 'C_com']]
        labels = ['Environmental', 'Infrastructure', 'Community']
        colors = [self.colors['env'], self.colors['infra'], self.colors['community']]

        # 饼图
        wedges, texts, autotexts = ax1.pie(sizes, labels=labels, colors=colors,
                                           autopct=lambda pct: f'${(pct / 100) * sum(sizes):.2f}M\n({pct:.1f}%)',
                                           startangle=90, textprops={'fontsize': 9})

        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        ax1.set_title('Optimal Investment Allocation', fontsize=12, fontweight='bold')

        # 条形图
        x_pos = np.arange(len(labels))
        ax2.bar(x_pos, sizes, color=colors, alpha=0.8, edgecolor='black')

        # 添加数值标签
        for i, v in enumerate(sizes):
            ax2.text(i, v + 0.1, f'${v:.2f}M',
                     ha='center', va='bottom', fontweight='bold', fontsize=10)

        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(labels, fontsize=11)
        ax2.set_ylabel('Million USD', fontsize=11)
        ax2.set_title('Investment Amounts', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')

        plt.suptitle('Investment Strategy Analysis', fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        return fig

    def create_comparison_chart(self, analysis):
        """创建基准与优化对比图"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()

        indicators = [
            ('Tourism Revenue', 'revenue', 'Thousand USD', 1),
            ('Carbon Emissions', 'emissions', 'Tons CO₂', 1e-3),
            ('Infrastructure Pressure', 'pressure', 'Index', 1),
            ('Resident Satisfaction', 'satisfaction', 'Score (0-100)', 1)
        ]

        for idx, (title, key, unit, scale) in enumerate(indicators):
            ax = axes[idx]

            baseline_val = analysis['baseline'][key] * scale
            optimal_val = analysis['indicators'][key] * scale

            bars = ax.bar(['Baseline', 'Optimized'], [baseline_val, optimal_val],
                          color=[self.colors['baseline'], self.colors['optimal']],
                          alpha=0.8, edgecolor='black')

            # 添加数值标签
            for bar, val in zip(bars, [baseline_val, optimal_val]):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, height * 1.02,
                        f'{val:,.1f}' if val > 100 else f'{val:.2f}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

            # 添加改进百分比
            improvement = analysis['improvements'][key]
            if improvement != 0:
                color = 'green' if improvement > 0 else 'red'
                sign = '+' if improvement > 0 else ''
                ax.text(0.5, max(baseline_val, optimal_val) * 0.9,
                        f'{sign}{improvement:.1f}%',
                        ha='center', va='bottom', fontsize=10,
                        fontweight='bold', color=color,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            ax.set_ylabel(unit, fontsize=10)
            ax.set_title(title, fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')

        plt.suptitle('Baseline vs Optimized Performance Comparison',
                     fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        return fig

    def create_detailed_summary(self, analysis):
        """创建详细总结表格"""
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axis('off')

        # 创建数据表格
        data = [
            ["PARAMETER", "VALUE", "UNIT", "IMPROVEMENT"],
            ["Visitor Capacity", f"{analysis['visitor_count']:,.0f}", "visitors/year", ""],
            ["Total Revenue", f"${analysis['indicators']['revenue']:,.2f}", "thousand USD",
             f"{analysis['improvements']['revenue']:+.1f}%"],
            ["Carbon Emissions", f"{analysis['indicators']['emissions'] / 1e3:.2f}", "kilotons CO₂",
             f"{analysis['improvements']['emissions']:+.1f}%"],
            ["Infrastructure Pressure", f"{analysis['indicators']['pressure']:.3f}", "index",
             f"{analysis['improvements']['pressure']:+.1f}%"],
            ["Resident Satisfaction", f"{analysis['indicators']['satisfaction']:.1f}", "score (0-100)",
             f"{analysis['improvements']['satisfaction']:+.1f}%"],
            ["Total Benefit Score", f"{analysis['benefit_score']:.4f}", "score", ""],
            ["Environmental Investment", f"${analysis['optimal_investment']['C_env']:.2f}", "million USD", ""],
            ["Infrastructure Investment", f"${analysis['optimal_investment']['C_inv']:.2f}", "million USD", ""],
            ["Community Investment", f"${analysis['optimal_investment']['C_com']:.2f}", "million USD", ""],
            ["Total Investment", f"${analysis['optimal_investment']['C_total']:.2f}", "million USD", ""]
        ]

        # 创建表格
        table = ax.table(cellText=data, loc='center', cellLoc='left',
                         colWidths=[0.25, 0.25, 0.2, 0.2])

        # 格式化表格
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)

        # 设置标题行样式
        for i in range(4):
            cell = table[(0, i)]
            cell.set_text_props(weight='bold', fontsize=11)
            cell.set_facecolor('#4F81BD')
            cell.set_text_props(color='white')

        # 设置交替行颜色
        for i in range(1, len(data)):
            for j in range(4):
                cell = table[(i, j)]
                if i % 2 == 0:
                    cell.set_facecolor('#F2F2F2')

        ax.set_title('Detailed Optimization Results Summary',
                     fontsize=14, fontweight='bold', pad=20)

        return fig

    def print_results(self, analysis):
        """打印优化结果"""
        print("=" * 80)
        print("SUSTAINABLE TOURISM MODEL - OPTIMIZATION RESULTS")
        print("=" * 80)

        print("\n[1] OPTIMAL INVESTMENT ALLOCATION (million $):")
        print("-" * 50)
        print(f"  Environmental Investment (C_env): ${analysis['optimal_investment']['C_env']:.2f}M")
        print(f"  Infrastructure Investment (C_inv): ${analysis['optimal_investment']['C_inv']:.2f}M")
        print(f"  Community Investment (C_com): ${analysis['optimal_investment']['C_com']:.2f}M")
        print(f"  Total Investment: ${analysis['optimal_investment']['C_total']:.2f}M")
        print(f"  Budget Limit: ${analysis['optimal_investment']['budget_limit']:.2f}M")

        print("\n[2] PREDICTED OUTCOMES:")
        print("-" * 50)
        print(f"  Visitor Capacity: {analysis['visitor_count']:,.0f} visitors/year")
        print(f"  Tourism Revenue: ${analysis['indicators']['revenue']:,.2f} thousand")
        print(f"  Carbon Emissions: {analysis['indicators']['emissions'] / 1e3:.2f} kilotons CO₂")
        print(f"  Infrastructure Pressure: {analysis['indicators']['pressure']:.3f} (index)")
        print(f"  Resident Satisfaction: {analysis['indicators']['satisfaction']:.1f}/100")

        print("\n[3] IMPROVEMENT vs BASELINE (%):")
        print("-" * 50)
        print(f"  Revenue: {analysis['improvements']['revenue']:+.2f}%")
        print(f"  Emissions Reduction: {analysis['improvements']['emissions']:+.2f}%")
        print(f"  Pressure Reduction: {analysis['improvements']['pressure']:+.2f}%")
        print(f"  Satisfaction Improvement: {analysis['improvements']['satisfaction']:+.2f}%")

        print(f"\n[4] TOTAL BENEFIT SCORE: {analysis['benefit_score']:.4f}")
        print("=" * 80)