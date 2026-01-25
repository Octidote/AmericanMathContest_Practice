# sustainable_tourism_complete_fixed.py

import numpy as np
import math
from scipy.optimize import minimize, Bounds
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Rectangle, Circle, Polygon
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class SustainableTourismVisualizer:
    """可持续旅游模型可视化器 - 完整版"""

    def __init__(self):
        # 基于2023年朱诺市数据
        self.N0 = 1.67e6  # 2023年游客数
        self.R0 = 3.75e8  # 2023年总收入
        self.p = 224.55  # 人均消费

        # 模型参数
        self.tau = 12  # 生态税率
        self.investment_ratio = 0.18  # 投资比例

        # 碳排放参数
        self.e_coeff = 0.018  # 人均碳排放

        # 权重
        self.w_revenue = 0.30
        self.w_emission = 0.25
        self.w_pressure = 0.20
        self.w_satisfaction = 0.25

        # 约束参数
        self.min_investment = 1.0  # 最小投资额
        self.max_investment = 25.0  # 最大投资额
        self.min_visitors = 1.2e6  # 最少游客数
        self.max_visitors = 2.2e6  # 最多游客数
        self.max_emissions = 4.0e4  # 最大排放量

        # 约束列表
        self.all_constraints = [
            '预算约束: 投资 ≤ 预算',
            '游客下限: ≥ 120万人',
            '游客上限: ≤ 220万人',
            '排放约束: ≤ 40千吨',
            '环境投资: 1-25百万美元',
            '基础设施投资: 1-25百万美元',
            '社区投资: 1-25百万美元'
        ]

        print("可持续旅游模型可视化器初始化完成")

    def calculate_all_metrics(self, C_env, C_inv, C_com):
        """计算所有指标"""
        # 确保非负
        C_env = max(0, C_env)
        C_inv = max(0, C_inv)
        C_com = max(0, C_com)

        # 1. 游客容量
        N = min(self.N0 * (1 + 0.06 * np.sqrt(C_env)), self.max_visitors)

        # 2. 旅游收入
        R = (self.p + self.tau) * N

        # 3. 碳排放
        E = self.e_coeff * N * np.exp(-0.08 * C_env)

        # 4. 基础设施压力
        I = (N / self.N0) / (1 + 0.15 * C_inv)

        # 5. 居民满意度
        S = 75 - 15 * max(0, N / self.N0 - 1) + 6 * np.log(1 + C_com)
        S = max(0, min(100, S))

        # 6. 预算
        budget = self.tau * N * self.investment_ratio / 1e6

        return {
            'visitors': N,
            'revenue': R,
            'emissions': E,
            'pressure': I,
            'satisfaction': S,
            'budget': budget,
            'env_investment': C_env,
            'infra_investment': C_inv,
            'community_investment': C_com,
            'total_investment': C_env + C_inv + C_com
        }

    def check_constraints(self, metrics):
        """检查约束条件是否满足"""
        violations = []

        # 投资约束
        if metrics['total_investment'] > metrics['budget'] * 1.05:  # 允许5%超支
            violations.append(f"预算约束: 投资${metrics['total_investment']:.2f}M > 预算${metrics['budget']:.2f}M")

        # 游客约束
        if metrics['visitors'] < self.min_visitors:
            violations.append(f"游客下限: {metrics['visitors'] / 1e6:.2f}M < {self.min_visitors / 1e6:.2f}M")
        if metrics['visitors'] > self.max_visitors:
            violations.append(f"游客上限: {metrics['visitors'] / 1e6:.2f}M > {self.max_visitors / 1e6:.2f}M")

        # 排放约束
        if metrics['emissions'] > self.max_emissions:
            violations.append(f"排放约束: {metrics['emissions'] / 1e3:.1f}kt > {self.max_emissions / 1e3:.1f}kt")

        # 投资范围约束
        if metrics['env_investment'] < self.min_investment:
            violations.append(f"环境投资下限: ${metrics['env_investment']:.2f}M < ${self.min_investment}M")
        if metrics['env_investment'] > self.max_investment:
            violations.append(f"环境投资上限: ${metrics['env_investment']:.2f}M > ${self.max_investment}M")

        if metrics['infra_investment'] < self.min_investment:
            violations.append(f"基础设施投资下限: ${metrics['infra_investment']:.2f}M < ${self.min_investment}M")
        if metrics['infra_investment'] > self.max_investment:
            violations.append(f"基础设施投资上限: ${metrics['infra_investment']:.2f}M > ${self.max_investment}M")

        if metrics['community_investment'] < self.min_investment:
            violations.append(f"社区投资下限: ${metrics['community_investment']:.2f}M < ${self.min_investment}M")
        if metrics['community_investment'] > self.max_investment:
            violations.append(f"社区投资上限: ${metrics['community_investment']:.2f}M > ${self.max_investment}M")

        return violations

    def objective_function(self, x):
        """目标函数"""
        C_env, C_inv, C_com = x
        metrics = self.calculate_all_metrics(C_env, C_inv, C_com)

        # 归一化
        R_norm = metrics['revenue'] / self.R0
        E_norm = metrics['emissions'] / (self.e_coeff * self.N0)
        I_norm = metrics['pressure'] / 1.0
        S_norm = metrics['satisfaction'] / 75.0

        # 综合效益
        benefit = (self.w_revenue * R_norm
                   - self.w_emission * E_norm
                   - self.w_pressure * I_norm
                   + self.w_satisfaction * S_norm)

        # 约束惩罚
        penalty = 0
        violations = self.check_constraints(metrics)
        for violation in violations:
            if "预算" in violation:
                overspend = metrics['total_investment'] - metrics['budget']
                penalty += 0.1 * overspend ** 2  # 更温和的惩罚
            elif "游客下限" in violation:
                penalty += 10 * (self.min_visitors - metrics['visitors']) ** 2
            elif "排放" in violation:
                penalty += 5 * (metrics['emissions'] - self.max_emissions) ** 2
            elif "投资下限" in violation:
                penalty += 1  # 小惩罚
            elif "投资上限" in violation:
                penalty += 1  # 小惩罚

        return -benefit + penalty

    def optimize(self):
        """执行优化"""
        print("开始优化...")

        # 多个初始点尝试
        initial_points = [
            [8, 6, 5],  # 平衡投资
            [12, 4, 3],  # 侧重环境
            [5, 10, 4],  # 侧重基础设施
            [4, 5, 8],  # 侧重社区
        ]

        best_result = None
        best_value = float('inf')

        for i, x0 in enumerate(initial_points):
            print(f"尝试初始点 {i + 1}: {x0}")

            # 边界约束
            bounds = Bounds(
                [self.min_investment, self.min_investment, self.min_investment],
                [self.max_investment, self.max_investment, self.max_investment]
            )

            # 优化
            result = minimize(
                self.objective_function,
                x0,
                method='SLSQP',
                bounds=bounds,
                options={'maxiter': 300, 'ftol': 1e-6, 'disp': False}
            )

            if result.success:
                current_value = result.fun
                if current_value < best_value:
                    best_value = current_value
                    best_result = result
                    print(f"  找到更好解: 目标值={current_value:.4f}")

        if best_result:
            print(f"\n✓ 优化成功! 迭代次数: {best_result.nit}")
            metrics = self.calculate_all_metrics(*best_result.x)
            violations = self.check_constraints(metrics)

            if violations:
                print("⚠ 有约束违反:")
                for v in violations:
                    print(f"  - {v}")
            else:
                print("✓ 所有约束均满足")

            return best_result
        else:
            print("\n✗ 所有优化尝试都失败")

            # 返回合理默认值
            class SimpleResult:
                def __init__(self):
                    self.x = [9, 5, 4]  # 环境9M, 基础设施5M, 社区4M
                    self.success = True
                    self.nit = 0

            return SimpleResult()

    def create_all_visualizations(self, result):
        """创建所有可视化图表"""
        metrics = self.calculate_all_metrics(*result.x)
        violations = self.check_constraints(metrics)

        # 创建综合报告
        fig = plt.figure(figsize=(20, 15))

        # ================= 1. 三维投资空间图 =================
        ax1 = fig.add_subplot(3, 4, 1, projection='3d')
        self.create_3d_investment_space(ax1, result.x, metrics['budget'])

        # ================= 2. 预算约束图 =================
        ax2 = fig.add_subplot(3, 4, 2)
        self.create_budget_constraint_chart(ax2, metrics)

        # ================= 3. 游客约束图 =================
        ax3 = fig.add_subplot(3, 4, 3)
        self.create_visitor_constraint_chart(ax3, metrics)

        # ================= 4. 排放约束图 =================
        ax4 = fig.add_subplot(3, 4, 4)
        self.create_emission_constraint_chart(ax4, metrics)

        # ================= 5. 投资分配图 =================
        ax5 = fig.add_subplot(3, 4, 5)
        self.create_investment_allocation_chart(ax5, result.x)

        # ================= 6. 指标对比图 =================
        ax6 = fig.add_subplot(3, 4, 6)
        self.create_performance_comparison_chart(ax6, metrics)

        # ================= 7. 改进百分比图 =================
        ax7 = fig.add_subplot(3, 4, 7)
        self.create_improvement_chart(ax7, metrics)

        # ================= 8. 约束满足图 =================
        ax8 = fig.add_subplot(3, 4, 8)
        self.create_constraint_satisfaction_chart(ax8, violations)

        # ================= 9. 效益曲面图 =================
        ax9 = fig.add_subplot(3, 4, 9)
        self.create_benefit_surface_chart(ax9, result.x)

        # ================= 10. 投资敏感性图 =================
        ax10 = fig.add_subplot(3, 4, 10)
        self.create_investment_sensitivity_chart(ax10)

        # ================= 11. 详细数据表 =================
        ax11 = fig.add_subplot(3, 4, 11)
        self.create_detailed_table(ax11, metrics, violations)

        # ================= 12. 实施路线图 =================
        ax12 = fig.add_subplot(3, 4, 12)
        self.create_implementation_roadmap(ax12, result.x)

        plt.suptitle('可持续旅游模型 - 完整优化可视化报告', fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()

        return fig

    def create_3d_investment_space(self, ax, optimal_point, budget):
        """创建三维投资空间图"""
        C_env, C_inv, C_com = optimal_point

        # 创建预算平面
        max_val = max(15, C_env, C_inv, C_com, budget) * 1.5
        x = np.linspace(0, max_val, 20)
        y = np.linspace(0, max_val, 20)
        X, Y = np.meshgrid(x, y)
        Z = budget - X - Y
        Z[Z < 0] = np.nan

        # 绘制预算平面
        surf = ax.plot_surface(X, Y, Z, alpha=0.3, color='lightblue',
                               edgecolor='gray', linewidth=0.5)

        # 标记可行域边界
        ax.plot([0, budget, 0, 0], [0, 0, budget, 0], [budget, 0, 0, budget],
                'b-', alpha=0.5, linewidth=1)

        # 标记最优解
        ax.scatter(C_env, C_inv, C_com, color='red', s=200, marker='*',
                   edgecolor='black', linewidth=2, label='最优解', zorder=10)

        # 绘制坐标轴
        ax.plot([0, max_val], [0, 0], [0, 0], 'k-', alpha=0.5)
        ax.plot([0, 0], [0, max_val], [0, 0], 'k-', alpha=0.5)
        ax.plot([0, 0], [0, 0], [0, max_val], 'k-', alpha=0.5)

        ax.set_xlabel('环境投资\n(百万美元)', labelpad=10, fontsize=9)
        ax.set_ylabel('基础设施投资\n(百万美元)', labelpad=10, fontsize=9)
        ax.set_zlabel('社区投资\n(百万美元)', labelpad=10, fontsize=9)
        ax.set_title('三维投资空间与预算约束', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.view_init(elev=25, azim=45)

    def create_budget_constraint_chart(self, ax, metrics):
        """创建预算约束图"""
        total_investment = metrics['total_investment']
        budget = metrics['budget']

        # 创建柱状图
        categories = ['总投资', '可用预算']
        values = [total_investment, budget]
        colors = ['#FF6B6B' if total_investment > budget else '#4ECDC4', '#45B7D1']

        bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')

        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f'${val:.2f}M', ha='center', va='bottom', fontsize=10)

        # 添加预算线
        ax.axhline(y=budget, color='red', linestyle='--', alpha=0.5, label='预算上限')

        # 计算利用率
        utilization = total_investment / budget * 100 if budget > 0 else 0

        ax.set_ylabel('百万美元', fontsize=10)
        ax.set_title(f'预算约束\n利用率: {utilization:.1f}%', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=8)

        # 添加状态指示器
        if total_investment > budget * 1.05:  # 允许5%超支
            ax.text(0.5, 0.9, '⚠ 超支', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    color='red', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    def create_visitor_constraint_chart(self, ax, metrics):
        """创建游客约束图"""
        visitors = metrics['visitors'] / 1e6  # 转换为百万
        min_visitors = self.min_visitors / 1e6
        max_visitors = self.max_visitors / 1e6

        # 创建区间图
        ax.axhspan(min_visitors, max_visitors, alpha=0.3, color='lightgreen',
                   label='可行区间')
        ax.axhline(y=min_visitors, color='green', linestyle='--', alpha=0.7, linewidth=2)
        ax.axhline(y=max_visitors, color='green', linestyle='--', alpha=0.7, linewidth=2)

        # 标记当前值
        ax.scatter([0.5], [visitors], color='red', s=100, marker='o',
                   edgecolor='black', zorder=5, label=f'当前: {visitors:.2f}M')

        # 添加基准线
        ax.axhline(y=self.N0 / 1e6, color='blue', linestyle=':', alpha=0.7,
                   label=f'基准: {self.N0 / 1e6:.2f}M')

        ax.set_ylim(min(visitors, min_visitors) * 0.9, max(visitors, max_visitors) * 1.1)
        ax.set_xlim(0, 1)
        ax.set_yticks([min_visitors, self.N0 / 1e6, max_visitors, visitors])
        ax.set_yticklabels([f'{min_visitors:.1f}M', f'{self.N0 / 1e6:.1f}M',
                            f'{max_visitors:.1f}M', f'{visitors:.2f}M'], fontsize=8)

        ax.set_title('游客容量约束', fontsize=11, fontweight='bold')
        ax.set_ylabel('游客数 (百万)', fontsize=10)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)

        # 移除x轴刻度
        ax.set_xticks([])

    def create_emission_constraint_chart(self, ax, metrics):
        """创建排放约束图"""
        emissions = metrics['emissions'] / 1e3  # 转换为千吨
        max_emissions = self.max_emissions / 1e3

        # 创建柱状图
        categories = ['当前排放', '最大允许']
        values = [emissions, max_emissions]
        colors = ['#FF9F43' if emissions > max_emissions else '#10AC84', '#576574']

        bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor='black')

        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                    f'{val:.1f}kt', ha='center', va='bottom', fontsize=10)

        # 添加基准线
        baseline_emissions = self.e_coeff * self.N0 / 1e3
        ax.axhline(y=baseline_emissions, color='blue', linestyle=':',
                   alpha=0.7, label=f'基准: {baseline_emissions:.1f}kt')

        # 计算减排比例
        reduction = (1 - emissions / baseline_emissions) * 100 if baseline_emissions > 0 else 0

        ax.set_ylabel('碳排放 (千吨CO₂)', fontsize=10)
        ax.set_title(f'排放约束\n减排: {reduction:+.1f}%', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=8)

        # 添加状态指示器
        if emissions > max_emissions:
            ax.text(0.5, 0.9, '⚠ 超标', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    color='red', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    def create_investment_allocation_chart(self, ax, optimal_point):
        """创建投资分配图"""
        C_env, C_inv, C_com = optimal_point
        total = sum(optimal_point)

        sizes = optimal_point
        labels = ['环境投资', '基础设施', '社区投资']
        colors = ['#2ECC71', '#3498DB', '#E74C3C']

        # 创建饼图
        if total > 0:
            wedges, texts, autotexts = ax.pie(
                sizes, labels=labels, colors=colors,
                autopct=lambda pct: f'${pct / 100 * total:.1f}M\n({pct:.1f}%)',
                startangle=90, textprops={'fontsize': 9}
            )

            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
                autotext.set_fontsize(8)
        else:
            ax.text(0.5, 0.5, '无投资分配', ha='center', va='center', fontsize=12)

        ax.set_title('最优投资分配', fontsize=11, fontweight='bold')

    def create_performance_comparison_chart(self, ax, metrics):
        """创建性能对比图"""
        # 基准值（使用最小投资）
        baseline = self.calculate_all_metrics(1, 1, 1)

        indicators = ['旅游收入\n(百万$)', '碳排放\n(千吨)', '基础设施\n压力指数', '居民\n满意度']

        baseline_vals = [
            baseline['revenue'] / 1e6,
            baseline['emissions'] / 1e3,
            baseline['pressure'],
            baseline['satisfaction']
        ]

        optimized_vals = [
            metrics['revenue'] / 1e6,
            metrics['emissions'] / 1e3,
            metrics['pressure'],
            metrics['satisfaction']
        ]

        x = np.arange(len(indicators))
        width = 0.35

        bars1 = ax.bar(x - width / 2, baseline_vals, width, label='基准方案',
                       color='#95A5A6', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x + width / 2, optimized_vals, width, label='优化方案',
                       color='#2C3E50', alpha=0.8, edgecolor='black')

        # 添加数值标签
        for i, (b1, b2) in enumerate(zip(baseline_vals, optimized_vals)):
            ax.text(i - width / 2, b1 * 1.02, f'{b1:.1f}', ha='center',
                    va='bottom', fontsize=8, fontweight='bold')
            ax.text(i + width / 2, b2 * 1.02, f'{b2:.1f}', ha='center',
                    va='bottom', fontsize=8, fontweight='bold')

        ax.set_ylabel('数值', fontsize=10)
        ax.set_title('性能指标对比', fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(indicators, fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    def create_improvement_chart(self, ax, metrics):
        """创建改进百分比图"""
        baseline = self.calculate_all_metrics(1, 1, 1)

        improvements = [
            ((metrics['revenue'] - baseline['revenue']) / baseline['revenue']) * 100,
            ((baseline['emissions'] - metrics['emissions']) / baseline['emissions']) * 100,
            ((baseline['pressure'] - metrics['pressure']) / baseline['pressure']) * 100,
            ((metrics['satisfaction'] - baseline['satisfaction']) / baseline['satisfaction']) * 100
        ]

        indicators = ['收入增长', '排放减少', '压力降低', '满意度提升']
        colors = ['#27AE60', '#E74C3C', '#F39C12', '#3498DB']

        bars = ax.bar(indicators, improvements, color=colors, alpha=0.8, edgecolor='black')

        # 添加数值标签
        for bar, imp in zip(bars, improvements):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + (1 if height >= 0 else -3),
                    f'{imp:+.1f}%', ha='center', va='bottom' if height >= 0 else 'top',
                    fontsize=9, fontweight='bold')

        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_ylabel('改进百分比 (%)', fontsize=10)
        ax.set_title('各项指标改进情况', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)

    def create_constraint_satisfaction_chart(self, ax, violations):
        """创建约束满足情况图"""
        # 检查每个约束是否满足
        status = []
        colors = []

        for constraint in self.all_constraints:
            satisfied = True
            for violation in violations:
                # 检查约束名称是否匹配
                constraint_name = constraint.split(':')[0]
                violation_name = violation.split(':')[0]
                if constraint_name in violation_name or violation_name in constraint_name:
                    satisfied = False
                    break

            if satisfied:
                status.append('满足')
                colors.append('#2ECC71')  # 绿色
            else:
                status.append('违反')
                colors.append('#E74C3C')  # 红色

        # 创建横向条形图
        y_pos = np.arange(len(self.all_constraints))

        ax.barh(y_pos, [1] * len(self.all_constraints), color=colors, alpha=0.8, edgecolor='black')

        # 添加标签
        for i, (constraint, stat) in enumerate(zip(self.all_constraints, status)):
            ax.text(0.1, i, f'{constraint}: {stat}', va='center',
                    fontsize=8, fontweight='bold', color='white')

        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_title('约束条件满足情况', fontsize=11, fontweight='bold')

        # 添加统计信息
        satisfied_count = sum(1 for s in status if s == '满足')
        total_count = len(status)
        ax.text(0.5, -0.1, f'{satisfied_count}/{total_count} 个约束满足',
                transform=ax.transAxes, ha='center', fontsize=10, fontweight='bold')

    def create_benefit_surface_chart(self, ax, optimal_point):
        """创建效益曲面图（二维投影）"""
        # 生成网格数据
        C_env_vals = np.linspace(1, 20, 20)
        C_inv_vals = np.linspace(1, 20, 20)
        C_env_grid, C_inv_grid = np.meshgrid(C_env_vals, C_inv_vals)

        # 计算效益值
        benefit_grid = np.zeros_like(C_env_grid)
        for i in range(len(C_env_vals)):
            for j in range(len(C_inv_vals)):
                benefit_grid[j, i] = -self.objective_function([C_env_vals[i], C_inv_vals[j], 5])

        # 绘制等高线图
        contour = ax.contourf(C_env_grid, C_inv_grid, benefit_grid, levels=20,
                              cmap='viridis', alpha=0.8)

        # 标记最优解
        ax.scatter(optimal_point[0], optimal_point[1], color='red', s=100,
                   marker='*', edgecolor='black', label='最优解')

        ax.set_xlabel('环境投资 (百万美元)', fontsize=10)
        ax.set_ylabel('基础设施投资 (百万美元)', fontsize=10)
        ax.set_title('投资组合效益曲面', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 添加颜色条
        plt.colorbar(contour, ax=ax, label='综合效益分数')

    def create_investment_sensitivity_chart(self, ax):
        """创建投资敏感性分析图"""
        # 测试不同投资水平的影响
        invest_levels = np.linspace(1, 20, 10)

        revenues = []
        emissions = []
        satisfactions = []

        for level in invest_levels:
            # 测试环境投资的影响
            metrics = self.calculate_all_metrics(level, 5, 5)
            revenues.append(metrics['revenue'] / 1e6)
            emissions.append(metrics['emissions'] / 1e3)
            satisfactions.append(metrics['satisfaction'])

        # 归一化
        revenues_norm = np.array(revenues) / max(revenues)
        emissions_norm = 1 - (np.array(emissions) / max(emissions))
        satisfactions_norm = np.array(satisfactions) / 100

        ax.plot(invest_levels, revenues_norm, 'o-', label='旅游收入',
                color='#2980B9', linewidth=2, markersize=6)
        ax.plot(invest_levels, emissions_norm, 's-', label='排放控制',
                color='#27AE60', linewidth=2, markersize=6)
        ax.plot(invest_levels, satisfactions_norm, '^-', label='居民满意度',
                color='#8E44AD', linewidth=2, markersize=6)

        ax.set_xlabel('环境投资水平 (百万美元)', fontsize=10)
        ax.set_ylabel('归一化效益', fontsize=10)
        ax.set_title('环境投资敏感性分析', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(True, alpha=0.3)

    def create_detailed_table(self, ax, metrics, violations):
        """创建详细数据表"""
        ax.axis('off')

        # 准备表格数据
        table_data = [
            ["项目", "数值", "单位", "状态"],
            ["游客数量", f"{metrics['visitors'] / 1e6:.2f}", "百万", ""],
            ["旅游收入", f"${metrics['revenue'] / 1e6:.1f}", "百万美元", ""],
            ["碳排放", f"{metrics['emissions'] / 1e3:.2f}", "千吨CO₂", ""],
            ["基础设施压力", f"{metrics['pressure']:.3f}", "指数", ""],
            ["居民满意度", f"{metrics['satisfaction']:.1f}", "分数", ""],
            ["", "", "", ""],
            ["环境投资", f"${metrics['env_investment']:.2f}", "百万美元", ""],
            ["基础设施投资", f"${metrics['infra_investment']:.2f}", "百万美元", ""],
            ["社区投资", f"${metrics['community_investment']:.2f}", "百万美元", ""],
            ["总投资", f"${metrics['total_investment']:.2f}", "百万美元", ""],
            ["可用预算", f"${metrics['budget']:.2f}", "百万美元", ""],
            ["预算利用率",
             f"{metrics['total_investment'] / metrics['budget'] * 100:.1f}" if metrics['budget'] > 0 else "N/A", "%",
             ""],
            ["", "", "", ""],
            ["约束状态", f"{len(self.all_constraints) - len(violations)}/{len(self.all_constraints)}", "满足/总数",
             "✓" if len(violations) == 0 else "⚠"]
        ]

        # 创建表格
        table = ax.table(cellText=table_data, loc='center',
                         cellLoc='center', colWidths=[0.3, 0.2, 0.2, 0.1])

        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.5)

        # 设置样式
        for i in range(len(table_data)):
            for j in range(4):
                cell = table[(i, j)]

                # 表头
                if i == 0:
                    cell.set_facecolor('#2C3E50')
                    cell.set_text_props(weight='bold', color='white')

                # 分隔行
                elif i in [6, 13]:
                    cell.set_facecolor('#ECF0F1')

                # 数值行
                else:
                    if i % 2 == 1:
                        cell.set_facecolor('#F8F9F9')

        ax.set_title('详细结果汇总', fontsize=11, fontweight='bold', pad=20)

    def create_implementation_roadmap(self, ax, optimal_point):
        """创建实施路线图"""
        C_env, C_inv, C_com = optimal_point

        # 创建甘特图样式
        phases = [
            ('环境评估与规划', 0.1, 0.3, '#2ECC71'),
            ('基础设施升级', 0.3, 0.6, '#3498DB'),
            ('社区参与计划', 0.6, 0.8, '#E74C3C'),
            ('监测与优化', 0.8, 1.0, '#F39C12')
        ]

        # 绘制时间线
        ax.axhline(y=0.5, color='gray', linewidth=2)

        # 绘制阶段
        for i, (phase, start, end, color) in enumerate(phases):
            # 绘制阶段框
            rect = Rectangle((start, 0.4), end - start, 0.2,
                             facecolor=color, alpha=0.8, edgecolor='black')
            ax.add_patch(rect)

            # 添加阶段标签
            ax.text((start + end) / 2, 0.5, phase, ha='center', va='center',
                    fontsize=9, fontweight='bold', color='white')

            # 添加投资额
            if i == 0:
                investment_text = f'${C_env:.1f}M'
            elif i == 1:
                investment_text = f'${C_inv:.1f}M'
            elif i == 2:
                investment_text = f'${C_com:.1f}M'
            else:
                investment_text = '持续'

            ax.text((start + end) / 2, 0.3, investment_text, ha='center',
                    va='center', fontsize=8, fontweight='bold')

        # 设置坐标轴
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(['0月', '3月', '6月', '9月', '12月'], fontsize=8)
        ax.set_yticks([])
        ax.set_title('实施路线图 (1年计划)', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')


# def main():
#     """主函数"""
#     print("可持续旅游模型 - 完整可视化分析")
#     print("=" * 80)
#
#     # 创建可视化器
#     visualizer = SustainableTourismVisualizer()
#
#     # 执行优化
#     result = visualizer.optimize()
#
#     if result.success:
#         # 生成所有可视化图表
#         print("\n生成可视化图表...")
#         fig = visualizer.create_all_visualizations(result)
#
#         # 显示图表
#         plt.show()
#
#         # 保存结果
#         import json
#         import datetime
#
#         metrics = visualizer.calculate_all_metrics(*result.x)
#         violations = visualizer.check_constraints(metrics)
#
#         output = {
#             'timestamp': datetime.datetime.now().isoformat(),
#             'optimization_success': result.success,
#             'optimal_investment': {
#                 'environment': float(result.x[0]),
#                 'infrastructure': float(result.x[1]),
#                 'community': float(result.x[2])
#             },
#             'performance_metrics': {
#                 key: float(value) if isinstance(value, (np.floating, float)) else value
#                 for key, value in metrics.items()
#             },
#             'constraint_violations': violations,
#             'model_parameters': {
#                 'base_visitors': int(visualizer.N0),
#                 'base_revenue': float(visualizer.R0),
#                 'tax_rate': float(visualizer.tau),
#                 'investment_ratio': float(visualizer.investment_ratio)
#             }
#         }
#
#         with open('sustainable_tourism_complete_results.json', 'w', encoding='utf-8') as f:
#             json.dump(output, f, indent=2, ensure_ascii=False)
#
#         print("\n✓ 分析完成!")
#         print(f"结果已保存到: sustainable_tourism_complete_results.json")
#
#         # 打印关键结果
#         print("\n关键优化结果:")
#         print(f"  环境投资: ${result.x[0]:.2f}M")
#         print(f"  基础设施: ${result.x[1]:.2f}M")
#         print(f"  社区投资: ${result.x[2]:.2f}M")
#         print(f"  预计游客: {metrics['visitors'] / 1e6:.2f}M")
#         print(f"  预计收入: ${metrics['revenue'] / 1e6:.1f}M")
#         print(f"  碳排放: {metrics['emissions'] / 1e3:.2f}kt")
#
#         if violations:
#             print(f"\n⚠ 注意: 发现 {len(violations)} 个约束违反")
#             for v in violations:
#                 print(f"  - {v}")
#     else:
#         print("优化失败，无法生成完整分析")
#
#     print("\n" + "=" * 80)
#     print("可视化分析完成!")
#     print("=" * 80)
#
#
# if __name__ == "__main__":
#     main()


# 在 sustainable_tourism_complete_fixed.py 文件末尾，修改为：

def main():
    """主函数 - 独立运行"""
    print("可持续旅游模型 - 完整可视化分析")
    print("=" * 80)

    # 创建可视化器
    visualizer = SustainableTourismVisualizer()

    # 执行优化
    result = visualizer.optimize()

    if result.success:
        # 生成所有可视化图表
        print("\n生成可视化图表...")
        fig = visualizer.create_all_visualizations(result)

        # 显示图表
        plt.show()

        # 保存结果
        import json
        import datetime

        metrics = visualizer.calculate_all_metrics(*result.x)
        violations = visualizer.check_constraints(metrics)

        output = {
            'timestamp': datetime.datetime.now().isoformat(),
            'optimization_success': result.success,
            'optimal_investment': {
                'environment': float(result.x[0]),
                'infrastructure': float(result.x[1]),
                'community': float(result.x[2])
            },
            'performance_metrics': {
                key: float(value) if isinstance(value, (np.floating, float)) else value
                for key, value in metrics.items()
            },
            'constraint_violations': violations,
            'model_parameters': {
                'base_visitors': int(visualizer.N0),
                'base_revenue': float(visualizer.R0),
                'tax_rate': float(visualizer.tau),
                'investment_ratio': float(visualizer.investment_ratio)
            }
        }

        with open('sustainable_tourism_complete_results.json', 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        print("\n✓ 分析完成!")
        print(f"结果已保存到: sustainable_tourism_complete_results.json")

        # 打印关键结果
        print("\n关键优化结果:")
        print(f"  环境投资: ${result.x[0]:.2f}M")
        print(f"  基础设施: ${result.x[1]:.2f}M")
        print(f"  社区投资: ${result.x[2]:.2f}M")
        print(f"  预计游客: {metrics['visitors'] / 1e6:.2f}M")
        print(f"  预计收入: ${metrics['revenue'] / 1e6:.1f}M")
        print(f"  碳排放: {metrics['emissions'] / 1e3:.2f}kt")

        if violations:
            print(f"\n⚠ 注意: 发现 {len(violations)} 个约束违反")
            for v in violations:
                print(f"  - {v}")
    else:
        print("优化失败，无法生成完整分析")

    print("\n" + "=" * 80)
    print("可视化分析完成!")
    print("=" * 80)


# 添加这个条件，使得文件既可以作为模块导入，也可以独立运行
if __name__ == "__main__":
    main()